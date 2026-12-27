"""Independently check the union of the actual custom Triton binaries behind all scored runs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from adaptive import machine, precision
from final06.protocol import read, sha, write
from final06.system_eval import HERE

from .control import OUT
from .holdout import EXP
from .integer_files import group_refs
from .share import DATA, save_table

CACHE = OUT / "instructions/unique"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def gather():
    binaries = {}
    domains = defaultdict(set)
    coverage = []
    for base in (HERE, EXP):
        for part in ("detections", "scores"):
            for record in group_refs(base, part):
                folder = base / part / record["trial"]
                p = read(folder / "proof.json")
                paths = (
                    [(folder / "machine.json", p.get("machine"))]
                    if part == "scores"
                    else [
                        (folder / "shapes" / (shape + ".json"), value)
                        for shape, value in p["shapes"].items()
                    ]
                )
                keys = set()
                for path, sig in paths:
                    if sha(path) != sig:
                        raise ValueError(("Changed instruction report", path))
                    rec = read(path)
                    rows = (
                        rec["binaries"]
                        if part == "scores"
                        else rec["machine"]["binaries"]
                    )
                    if not rows:
                        raise ValueError("Empty binary set")
                    for h, v in rows.items():
                        if binaries.setdefault(h, v) != v:
                            raise ValueError("Conflicting disassembly")
                        domains[h].add(record["model"])
                        keys.add(h)
                if len(keys) != record["kernels"]:
                    raise ValueError("Kernel coverage error")
                coverage.append({**record, "set_sha": digest(sorted(keys))})
    machine.require_integer(binaries)
    return binaries, coverage, domains


def identity():
    return {
        k: sha(Path(p))
        for k, p in (
            ("source", __file__),
            ("precision", precision.__file__),
            ("machine", machine.__file__),
            ("tool", machine.nvdisasm()),
        )
    }


def independent(records):
    tool = identity()
    CACHE.mkdir(parents=True, exist_ok=True)
    done = {}
    for p in CACHE.glob("batch-*.json"):
        group = read(p)
        if group["identity"] != tool or p.stem != "batch-" + digest(group):
            raise ValueError("Changed local audit implementation or receipt")
        for h, r in group["rows"].items():
            if h not in records or digest(records[h]) != r["report_sha"] or h in done:
                raise ValueError("Unexpected cached disassembly")
            done[h] = r
    todo = {k: v for k, v in records.items() if k not in done}
    print(
        "Binaries",
        len(records),
        "verified",
        len(done),
        "remaining",
        len(todo),
        flush=True,
    )
    if todo:
        files = machine.from_cache(todo)
        keys = sorted(files)
        for start in range(0, len(keys), 64):
            checked = {}
            for h in keys[start : start + 64]:
                file = files[h]
                ir = precision.intermediate(
                    {s: file.with_suffix("." + s).read_text() for s in ("ttir", "ptx")},
                    file.stem,
                )
                # Disassemble the exact bytes at the original cache path. No index lookup.
                sass = machine.disassemble(file, h)
                row = {**sass, "function": file.stem}
                if (
                    row != records[h]
                    or ir["floating_operand_types"]
                    or bool(ir["ptx_integer_mma"]) != bool(sass["opcodes"].get("IMMA"))
                ):
                    raise ValueError(("Mismatched integer binary", h))
                checked[h] = {"report_sha": digest(row), **ir}
            group = {"identity": tool, "rows": checked}
            write(CACHE / ("batch-" + digest(group) + ".json"), group)
            done.update(checked)
            if start % 512 == 0:
                print("Verified", len(done), len(records), flush=True)
    if set(done) != set(records) or identity() != tool:
        raise ValueError("Incomplete or changed disassembly")
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    records, coverage, domains = gather()
    verified = independent(records)
    summary = machine.require_integer(records)
    print(
        "Checked",
        len(records),
        "binaries",
        len(coverage),
        "receipts",
        summary["with_fp_opcode"],
        "with FP opcodes",
    )
    if args.partial:
        return
    cases = Counter((r["set"], r["model"]) for r in coverage)
    if (
        cases["COCO", "m04"] != 180
        or cases["OCHuman", "m04"] != 22
        or cases["OCHuman", "s16"] != 3
    ):
        raise ValueError("Unfinished evaluation")
    log = []
    for h, v in sorted(verified.items()):
        log.append(
            {
                "cubin_sha256": h,
                "domains": "+".join(sorted(domains[h])),
                "sass_sha256": records[h]["sass_sha256"],
                **v,
                "static_instructions": sum(records[h]["opcodes"].values()),
            }
        )
    save_table(OUT / "instructions/kernels.csv", log)
    save_table(OUT / "instructions/coverage.csv", coverage)
    write(
        DATA / "kernels.json",
        {
            "identity": identity(),
            "summary": summary,
            "files": {
                f: sha(OUT / "instructions" / f)
                for f in ("kernels.csv", "coverage.csv")
            },
            "ttir_ptx_with_float": sum(bool(r["floating_operand_types"]) for r in log),
            "unique_by_domain": dict(Counter(r["domains"] for r in log)),
            "receipts": {d + "-" + m: n for (d, m), n in cases.items()},
            "scope": "Recorded custom Triton kernels for detector and pose inference, excluding opaque vendor kernels, training, preprocessing and evaluation.",
        },
    )


if __name__ == "__main__":
    main()
