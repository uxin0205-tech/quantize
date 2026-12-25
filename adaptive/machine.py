"""Audit NVIDIA SASS from the exact compiled binaries used by the integer models.

Inputs are identified by SHA-256, independent of which cache directory is active.
Only the custom Triton kernels are covered, not the vendor ATen implementations.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

# Explicit set observed with nvdisasm on SM 120. Fail closed on an unfamiliar
# instruction, including alternate matrix instruction families.
INTEGER_OPS = frozenset(
    [
        "LDC",
        "LDCU",
        "S2R",
        "S2UR",
        "IADD3",
        "UMOV",
        "UIMAD",
        "UIADD3",
        "UISETP",
        "USHF",
        "PLOP3",
        "IMAD",
        "ULEA",
        "BRA",
        "MOV",
        "STL",
        "LOP3",
        "IABS",
        "CS2R",
        "SHF",
        "SGXT",
        "ISETP",
        "R2UR",
        "LEA",
        "PRMT",
        "SEL",
        "LDG",
        "IADD",
        "BAR",
        "STS",
        "LDL",
        "LDSM",
        "LDS",
        "IMMA",
        "NOP",
        "STG",
        "EXIT",
        "P2R",
        "ULOP3",
        "LDGSTS",
        "LDGDEPBAR",
        "DEPBAR",
        "USEL",
        "VIMNMX",
        "VIADD",
        "SHFL",
        "IMNMX",
        "CALL",
        "RET",
        "REDUX",
        "BSSY",
        "BSYNC",
        "WARPSYNC",
        "ENDCOLLECTIVE",
        "BPT",
    ]
)
RECIP = {"I2F", "F2I", "UI2F", "UF2I", "MUFU"}
FP_OPS = RECIP | {"HFMA2"}
LINE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?U?P(?:T|\d+)\s+)?([A-Za-z0-9_.]+)(?:\s+|;|$)"
)
IMM = re.compile(r"HFMA2 R\d+, -RZ, RZ, [0-9.eE+-]+, [0-9.eE+-]+(?:\s|;|$)")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def nvdisasm():
    path = Path(find_spec("triton").origin).parent / "backends/nvidia/bin/nvdisasm"
    if not path.is_file():
        raise FileNotFoundError(
            "This audit requires nvdisasm from Triton's NVIDIA backend"
        )
    return path


def parse(text):
    ops = Counter()
    constant_half = 0
    for line in text.splitlines():
        if not line.lstrip().startswith("/*"):
            continue
        m = LINE.match(line)
        if not m:
            raise ValueError(("Unrecognized instruction", line))
        full = m[1]
        base = full.split(".", 1)[0]
        # SM120 barriers and matrix stores. Match exact spellings so other
        # opcode modifiers still require review.
        if base not in INTEGER_OPS | FP_OPS and full not in (
            "MEMBAR.SC.VC",
            "ERRBAR",
            "CGAERRBAR",
            "STSM.16.M88.4",
        ):
            raise ValueError(("Unclassified instruction", line))
        if base == "MUFU" and full != "MUFU.RCP":
            raise ValueError(("Unclassified special function", line))
        if base == "IMMA" and ".S8.S8" not in full:
            raise ValueError(("Unexpected integer matrix types", line))
        if base == "HFMA2" and IMM.search(line):
            constant_half += 1
        ops[base] += 1
    if not ops["EXIT"]:
        raise ValueError("No complete GPU kernel in disassembly")
    return {"opcodes": dict(sorted(ops.items())), "hfma2_literals": constant_half}


def disassemble(path, sig):
    if sha(path.read_bytes()) != sig:
        raise ValueError("Mismatch between recorded and disassembled kernels")
    text = subprocess.check_output([str(nvdisasm()), "-c", str(path)], text=True)
    parsed = parse(text)
    parsed["sass_sha256"] = sha(text.encode())
    return parsed


def summarize(rows):
    counts = Counter()
    with_fp = 0
    rcp = 0
    literals = 0
    funcs = Counter()
    for item in rows.values():
        ops = item["opcodes"]
        counts.update(ops)
        with_fp += int(bool(FP_OPS.intersection(ops)))
        rcp += int("MUFU" in ops)
        literals += item["hfma2_literals"]
        funcs.update([item["function"]])
    return {
        "kernels": len(rows),
        "with_fp_opcode": with_fp,
        "with_rcp": rcp,
        "hfma2_literals": literals,
        "opcodes": dict(sorted(counts.items())),
        "functions": dict(sorted(funcs.items())),
    }


def require_integer(rows):
    total = summarize(rows)
    bad = {
        h: k["function"] for h, k in rows.items() if FP_OPS.intersection(k["opcodes"])
    }
    if bad or not total["kernels"]:
        raise ValueError(
            ("SASS audit failed", len(bad), Counter(bad.values()), list(bad)[:2])
        )
    return total


def from_cache(compiled):
    root = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    wanted = {k["function"] for k in compiled.values()}
    files = {}
    for path in root.glob("*/*.cubin"):
        if path.stem in wanted:
            key = sha(path.read_bytes())
            if key in compiled:
                files[key] = path
    if set(files) != set(compiled):
        missing = set(compiled) - set(files)
        raise FileNotFoundError(
            ("Missing exact binaries", len(missing), sorted(missing)[:2])
        )
    return files


def collect(compiled, binaries=None, jobs=2):
    if not compiled:
        raise ValueError("Missing kernels")
    with TemporaryDirectory() as tmp:
        if binaries is None:
            paths = from_cache(compiled)
        else:
            if set(binaries) != set(compiled):
                raise ValueError("Incomplete binary trace")
            paths = {}
            for sig, buf in binaries.items():
                paths[sig] = Path(tmp) / (sig + ".cubin")
                paths[sig].write_bytes(buf)

        def checked(h):
            info = compiled[h]
            row = disassemble(paths[h], h)
            if bool(info.get("ptx_integer_mma")) != bool(row["opcodes"].get("IMMA")):
                raise ValueError(("Different matrix instructions", h))
            return {**row, "function": info["function"]}

        ids = sorted(compiled)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = dict(zip(ids, pool.map(checked, ids), strict=True))
    return {
        "scope": "Static instructions for exercised custom Triton kernels only",
        "disassembler": subprocess.check_output(
            [str(nvdisasm()), "--version"], text=True
        ).strip(),
        "disassembler_sha256": sha(nvdisasm().read_bytes()),
        "summary": summarize(rows),
        "binaries": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    compiled, entries = {}, {}
    for path in args.files:
        raw = path.read_bytes()
        kernels = json.loads(raw)["triton_cubin"]
        if str(path) in entries or not kernels:
            raise ValueError(("Duplicate or empty ledger", path))
        for h, item in kernels.items():
            if (
                item["floating_operand_types"]
                or compiled.setdefault(h, item)["function"] != item["function"]
            ):
                raise ValueError(("Kernel signature", path, h))
        entries[str(path)] = {"sha256": sha(raw), "ids": sorted(kernels)}
    data = collect(compiled)
    rows = data["binaries"]
    for entry in entries.values():
        entry["summary"] = summarize({h: rows[h] for h in entry["ids"]})
    data["ledgers"] = entries
    data["rcp_ptx_mismatches"] = [
        h
        for h, k in rows.items()
        if bool(compiled[h]["ptx_integer_division"]) != bool(k["opcodes"].get("MUFU"))
    ]
    if args.strict:
        require_integer(rows)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    print(data["summary"])


if __name__ == "__main__":
    main()
