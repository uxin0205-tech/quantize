"""Reuse exact, independently checked S16 instruction reports across image shapes.

The main detector still traces every kernel and checks its own TTIR and PTX.
Only duplicate nvdisasm invocations are avoided. Missing or new binaries always
go through the original disassembler. No network outputs are cached here.
"""

import json
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from adaptive import machine

from .protocol import RUN, read, sha, write
from .system_eval import HERE

CACHE = RUN / "study27/instructions"
INDEX = CACHE / "verified.json"
SOURCE = ("n27s1221", "n27w1221")


def identity():
    return {
        "machine": sha(Path(machine.__file__)),
        "tool": sha(machine.nvdisasm()),
        "checker": sha(Path(__file__)),
    }


def reference():
    source = {}
    rows = {}
    for name in SOURCE:
        folder = HERE / "detections" / name
        report = read(folder / "proof.json")
        if (
            len(report["shapes"]) != 28
            or report["images"] != 5000
            or report["with_fp_opcode"]
            or report["source"] != sha(HERE / "sources.json")
            or report["batch"] != 1
        ):
            raise ValueError("Incomplete base trace")
        seen = set()
        for shape, digest in report["shapes"].items():
            f = folder / "shapes" / (shape + ".json")
            if sha(f) != digest:
                raise ValueError("Changed S16 trace")
            binaries = read(f)["machine"]["binaries"]
            machine.require_integer(binaries)
            seen.update(binaries)
            for h, item in binaries.items():
                if item != rows.setdefault(h, item):
                    raise ValueError("Different SASS reports for identical cubin bytes")
        if report["kernels"] != len(seen):
            raise ValueError("Missing kernels")
        source[name] = sha(folder / "proof.json")
    return source, rows


def build():
    """Re-disassemble unique cubins once on CPU, comparing every field with the original."""
    from adaptive.precision import intermediate

    start = time.monotonic()
    origin, rows = reference()
    tool = identity()
    files = machine.from_cache(rows)
    progress = Counter()
    hashes = {}
    print("Verifying", len(files), "distinct binary blobs", flush=True)
    for start_index in range(0, len(files), 96):
        batch = sorted(files)[start_index : start_index + 96]
        compiled = {}
        binaries = {}
        for h in batch:
            p = files[h]
            asm = {
                suffix: p.with_suffix("." + suffix).read_text()
                for suffix in ("ttir", "ptx")
            }
            if p.stem != rows[h]["function"]:
                raise ValueError("Unexpected function")
            compiled[h] = intermediate(asm, p.stem)
            binaries[h] = p.read_bytes()
        report = machine.collect(compiled, binaries)
        if report["disassembler_sha256"] != tool["tool"]:
            raise ValueError("Tool version changed while checking")
        machine.require_integer(report["binaries"])
        for h, v in report["binaries"].items():
            if v != rows[h]:
                raise ValueError(("Independent disassembly differs", h))
            hashes[h] = machine.sha(json.dumps(v, sort_keys=True).encode())
            progress[v["function"]] += 1
        print("verified", len(hashes), round(time.monotonic() - start, 1), flush=True)
    if set(hashes) != set(rows) or identity() != tool:
        raise ValueError("Incomplete validation")
    write(
        INDEX,
        {
            "checks": dict(sorted(hashes.items())),
            "source": origin,
            "identity": tool,
            "disassembler": report["disassembler"],
            "functions": dict(sorted(progress.items())),
            "scope": report["scope"],
        },
    )
    print("Independent instruction check", sha(INDEX), flush=True)


@lru_cache(maxsize=1)
def load():
    doc = read(INDEX)
    if doc["identity"] != identity():
        return None
    origin, rows = reference()
    if (
        doc["source"] != origin
        or set(rows) != set(doc["checks"])
        or any(
            machine.sha(json.dumps(v, sort_keys=True).encode()) != doc["checks"][h]
            for h, v in rows.items()
        )
    ):
        raise ValueError("The independent instruction evidence changed")
    return doc, rows


def collect(compiled, binaries=None, jobs=2):
    if not INDEX.is_file() or binaries is None or not compiled:
        return machine.collect(compiled, binaries, jobs)
    data = load()
    if data is None:
        return machine.collect(compiled, binaries, jobs)
    doc, prior = data
    if set(compiled) != set(binaries):
        raise ValueError("Incomplete binary trace")
    known = {}
    for h, info in compiled.items():
        if machine.sha(binaries[h]) != h:
            raise ValueError("Recorded cubin SHA-256 mismatch")
        if h not in prior:
            continue
        item = prior[h]
        if info["function"] != item["function"] or bool(
            info.get("ptx_integer_mma")
        ) != bool(item["opcodes"].get("IMMA")):
            raise ValueError("Function or matrix instructions differ")
        known[h] = item
    fresh = set(compiled) - set(known)
    if fresh:
        more = machine.collect(
            {k: compiled[k] for k in fresh}, {k: binaries[k] for k in fresh}, jobs
        )
        if more["disassembler_sha256"] != doc["identity"]["tool"]:
            raise ValueError("Disassembler drift")
        known.update(more["binaries"])
    rows = dict(sorted(known.items()))
    if set(rows) != set(compiled):
        raise ValueError("Not all kernels have been checked")
    summary = machine.require_integer(rows)
    print(
        "instruction checks",
        len(rows) - len(fresh),
        "exact matches,",
        len(fresh),
        "new",
        flush=True,
    )
    return {
        "scope": doc["scope"],
        "disassembler": doc["disassembler"],
        "disassembler_sha256": doc["identity"]["tool"],
        "summary": summary,
        "binaries": rows,
    }


if __name__ == "__main__":
    build()
