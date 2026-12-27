"""Verify equivalence of CPU audit reuse and the detector's full per-shape records."""

import argparse
from collections import Counter
from unittest.mock import patch

from adaptive import machine
from final06 import verified_sass as audit
from final06.protocol import ROOT, read, sha, write
from final06.system_eval import HERE

from .control import OUT
from .holdout import DETECTORS, EXP
from .plan import ARMS, SEEDS, name

FIRST = "6eddf2be4b54a11233f822a6c18673c003da1105c9583817d10f60b2b51ee148"


def check_inputs():
    from adaptive.precision import intermediate

    doc, rows = audit.load()
    sample = read(HERE / "detections/n27s1221/shapes/224x672.json")["machine"][
        "binaries"
    ]
    files = machine.from_cache(sample)
    compiled = {}
    binaries = {}
    for h, f in files.items():
        asm = {key: f.with_suffix("." + key).read_text() for key in ("ttir", "ptx")}
        compiled[h] = intermediate(asm, f.stem)
        binaries[h] = f.read_bytes()
    direct = machine.collect(compiled, binaries)
    cached = audit.collect(compiled, binaries)
    if direct != cached or direct["binaries"] != sample:
        raise ValueError("Audit reuse differs")
    cases = {}
    missing = dict(rows)
    k = next(iter(sample))
    missing.pop(k)
    with patch.object(audit, "load", return_value=(doc, missing)):
        if audit.collect(compiled, binaries) != direct:
            raise ValueError("Fallback misreported fresh code")
        cases["new_binary"] = True
    for key, ir, b in [
        ("missing", compiled, {k: binaries[k]}),
        ("corrupt", compiled, {**binaries, k: binaries[k] + b"x"}),
        ("function", {**compiled, k: {**compiled[k], "function": "invalid"}}, binaries),
        (
            "mma",
            {
                **compiled,
                k: {
                    **compiled[k],
                    "ptx_integer_mma": not compiled[k]["ptx_integer_mma"],
                },
            },
            binaries,
        ),
    ]:
        try:
            audit.collect(ir, b)
        except ValueError:
            cases[key] = True
        else:
            raise ValueError(("Expected a rejection", key))
    report = {
        "profile": "n27s1221",
        "shape": "224x672",
        "entries": len(sample),
        "tool": doc["identity"],
        "index": sha(audit.INDEX),
        "functions": doc["functions"],
        "direct_equals_cached": True,
        "controls": cases,
    }
    write(OUT / "instructions/test.json", report)
    print(report)


def trace_counts(det, trace, segments, prior, direct):
    """A resumed process reads completed shards and rebuilds only its own SASS set."""
    done = set()
    counts = Counter()
    for entry in trace:
        local = set()
        pending = None
        log = (OUT / "tasks" / entry["log"]).read_text()
        for line in log.splitlines():
            items = line.split()
            if line.startswith("instruction checks "):
                if pending is not None or direct:
                    raise ValueError(("Unexpected cached disassembly", det))
                pending = int(items[2]), int(items[5])
                continue
            if len(items) != 4 or items[0] != det or items[1] not in segments:
                continue
            shape = items[1]
            samples, total, keys = segments[shape]
            # Each shard also logs periodic within-shard image counts.
            if items[2:] != [str(samples), str(total)]:
                continue
            if shape in done:
                if pending is not None:
                    raise ValueError(("Unexpected repeated shard", det, shape))
                continue
            new = keys - local
            expected = (
                (len(new & prior), len(new - prior)) if new and not direct else None
            )
            if pending != expected:
                raise ValueError(("Incomplete CPU log", det, shape, pending, expected))
            counts["match"] += pending[0] if pending else 0
            counts["new"] += pending[1] if pending else len(new)
            pending = None
            done.add(shape)
            local.update(keys)
        if pending is not None:
            raise ValueError(("Incomplete trace at interruption", det))
    if done != set(segments):
        raise ValueError(("Missing shard log", det))
    return counts


def results(partial=False, all_direct=False):
    from .share import DATA, save_table

    check = read(OUT / "instructions/test.json")
    doc, prior = audit.load()
    if (
        not check["direct_equals_cached"]
        or check["index"] != sha(audit.INDEX)
        or doc["identity"] != check["tool"]
    ):
        raise ValueError("Different disassembler cache")
    groups = [(HERE, name(a, s)) for s in SEEDS for a in ARMS]
    groups.extend([(HERE, "r27b"), (HERE, "r27c")])
    groups.extend((EXP, det) for det in DETECTORS)
    records = []
    for base, det in groups:
        d = base / "detections" / det
        if partial and not (d / "proof.json").exists():
            continue
        p = read(d / "proof.json")
        first = all_direct or det in ("n27s1221", "n27w1221", "n27j1221")
        job = (
            "stage-detect-" + det
            if det.startswith("n27")
            else "external-calibration-detect-" + det
            if det.startswith("r27")
            else "external-detect-" + det
        )
        trace = read(OUT / "tasks" / (job + ".json"))["attempts"]
        kernels = {}
        segments = {}
        images = 0
        for part, digest in p["shapes"].items():
            f = d / "shapes" / (part + ".json")
            if sha(f) != digest:
                raise ValueError("Incorrect shape report")
            record = read(f)
            images += len(record["ids"])
            binaries = record["machine"]["binaries"]
            for k, value in binaries.items():
                if (
                    kernels.setdefault(k, value) != value
                    or prior.get(k, value) != value
                ):
                    raise ValueError("Inconsistent evidence")
            segments[part] = images, len(kernels), set(binaries)
        if p["kernels"] != len(kernels) or p["with_fp_opcode"] or p["batch"] != 1:
            raise ValueError(det)
        machine.require_integer(kernels)
        matched = len(set(prior).intersection(kernels))
        counts = trace_counts(det, trace, segments, set(prior), first)
        if (
            images != p["images"]
            or counts.total() < len(kernels)
            or (
                len(trace) == 1
                and (
                    counts.total() != len(kernels)
                    or counts["match"] != (0 if first else matched)
                )
            )
        ):
            raise ValueError(("Missing CPU audit", det, counts, matched, len(kernels)))
        records.append(
            {
                "det": det,
                "dataset": "COCO" if base == HERE else "OCHuman",
                "shapes": len(p["shapes"]),
                "batch": p["batch"],
                "unique_binaries": len(kernels),
                "same_as_index": matched,
                "reused_disassemblies": counts["match"],
                "new_disassemblies": counts["new"],
                "attempts": len(trace),
                "repeat_checks_after_resume": counts.total() - len(kernels),
                "elapsed_is_lower_bound": any(
                    v["state"] == "running" for v in trace[:-1]
                ),
                "fp_opcodes": 0,
                "seconds_including_audit": round(
                    sum(v.get("elapsed", 0) for v in trace), 1
                ),
                "sha256": sha(d / "proof.json"),
            }
        )
    if not partial and len(records) != 20:
        raise ValueError("Incomplete S16 evidence")
    if not partial:
        save_table(DATA / "instructions.csv", records)
        write(
            DATA / "instructions.json",
            {
                **check,
                "full_checks": len(prior),
                "old_driver": FIRST,
                "new_driver": sha(ROOT / "final06/system_detect.py"),
                "all_direct": all_direct,
            },
        )
    print(
        "Verified",
        len(records),
        "S16 detectors,",
        sum(r["reused_disassemblies"] for r in records),
        "exact instruction matches",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--all-direct",
        action="store_true",
        help="Validate a clean run where no detector had a prior binary index",
    )
    args = p.parse_args()
    if args.test:
        check_inputs()
    else:
        results(args.partial, args.all_direct)
