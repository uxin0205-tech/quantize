"""Describe how frozen W4 positions, code choices and effective weights differ after QAT."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bitstorage import decode_groups
from final06.protocol import read, sha, write
from integer_ops import fixed

from . import plan, pose_plan
from .share import SHARE, M, Y, save_table

ZONES = {"yolo": ("neck",), "mamba": pose_plan.ZONES}
CELLS = ("center", "near", "limit", "outward")
DOC = Path(__file__).with_name("TRANSITIONS.md")


def decode(fields, shape):
    if any(v.dtype.kind not in "iu" for v in fields.values()):
        raise TypeError("Non-integer field")
    data = decode_groups(fields, math.prod(shape))
    w, frac = fixed(data, shape)
    return data["grid"], w.ravel().astype(np.int64), frac


def initial(fields, teacher, shape):
    q0, w0, frac = decode(fields, shape)
    _, ref, teacher_frac = decode(teacher, shape)
    common = max(frac, teacher_frac)
    if abs(frac - teacher_frac) > 24:
        raise ValueError("Unexpected fixed-point precision")
    reference = ref << (common - teacher_frac)
    w = w0 << (common - frac)
    grid = q0.astype(np.int32).ravel()
    alpha = fields.get("alphabet", np.arange(-8, 8)).astype(np.int32)
    idx = np.searchsorted(alpha, grid)
    gaps = np.diff(alpha)
    if len(alpha) != 16 or np.any(gaps <= 0) or not np.array_equal(alpha[idx], grid):
        raise ValueError("Invalid initial codebook")
    left = gaps[(idx - 1).clip(0, 14)]
    right = gaps[idx.clip(0, 14)]
    m = decode_groups(fields, grid.size)["mult"].astype(np.int64).reshape(-1, 1)
    step = np.where(m < 0, -m, 16 * m) << (common - frac)
    if not np.array_equal((step * q0).ravel(), w) or np.any(step <= 0):
        raise ValueError("Invalid scale or group order")
    d = reference - w
    outside = ((idx == 0) & (d < 0)) | ((idx == 15) & (d > 0))
    distance = (np.where(d < 0, left, right).reshape(q0.shape) * step).ravel()
    # These two comparisons use exact rational 1/4 and 49/100 thresholds.
    bins = (4 * np.abs(d) >= distance).astype(np.int32)
    bins += 100 * np.abs(d) >= 49 * distance
    bins[outside] = 3
    starts = idx.astype(np.int32) * 4 + bins
    if starts.min() < 0 or starts.max() >= 64:
        raise ValueError("Incorrect position")
    geometry = [
        (i, int(v), float((gaps[max(i - 1, 0)] + gaps[min(i, 14)]) / 2), c)
        for i, v in enumerate(alpha)
        for c in CELLS
    ]
    return starts, geometry, grid, w, reference, frac, common, alpha


def measure(init, fields, shape, baseline):
    cells, geometry, initial_q, initial_w, ref, initial_frac, common, alpha = init
    q, w, frac = decode(fields, shape)
    if frac != initial_frac or not np.array_equal(
        fields.get("alphabet", np.arange(-8, 8)), alpha
    ):
        raise ValueError("Changed codebook or exponent")
    q = q.ravel().astype(np.int32)
    w = w << (common - frac)
    if baseline is None:
        baseline = q
    change = q != initial_q
    ctrl = baseline != initial_q
    variables = {
        "changed_codes": change,
        "toward": ((q > initial_q) & (ref > initial_w))
        | ((q < initial_q) & (ref < initial_w)),
        "changed_values": w != initial_w,
        "both": change & ctrl,
        "only_method": change & ~ctrl,
        "only_control": ctrl & ~change,
        "different_final_code": q != baseline,
        "closer": np.abs(w - ref) < np.abs(initial_w - ref),
        "farther": np.abs(w - ref) > np.abs(initial_w - ref),
    }
    counts = {"n": np.bincount(cells, minlength=64)}
    for k, mask in variables.items():
        counts[k] = np.bincount(cells[mask], minlength=64)
    errors = {}
    for key, drift in (
        ("before_sse", initial_w - ref),
        ("after_sse", w - ref),
        ("teacher_energy", ref),
    ):
        errors[key] = np.bincount(
            cells,
            weights=np.square(np.ldexp(drift.astype(np.float64), -common)),
            minlength=64,
        )
    groups = {}
    for b in np.flatnonzero(counts["n"]):
        row = {k: int(v[b]) for k, v in counts.items()} | {
            k: float(v[b]) for k, v in errors.items()
        }
        if (
            row["both"] + row["only_method"] != row["changed_codes"]
            or row["toward"] > row["changed_codes"]
            or row["closer"] + row["farther"] > row["changed_values"]
        ):
            raise ValueError("Invalid paired partition")
        groups[geometry[b]] = row
    return groups, q


def families(area):
    if area == "yolo":
        from .neck import bank_at

        return (
            Y,
            plan.YOLO,
            bank_at(),
            plan.TEACHER,
            ((plan.PARENT, "scale", plan.ARMS),),
        )
    from .pose_fit import bank_at

    return (
        M,
        pose_plan.POSE,
        bank_at(),
        "w8_w8_w8_w8",
        tuple(
            (pose_plan.START[v], ctrl, tuple(a for a in pose_plan.ARMS if a[0] == v))
            for v, ctrl in (("u", "us"), ("d", "dm"))
        ),
    )


def run(area, test):
    category, root, bank, key, config = families(area)
    ref = bank.components(key)
    evidence = (
        {}
        if test
        else {(r["seed"], r["arm"]): r for r in read(root / "audit.json")["fits"]}
    )
    rows = []
    for source, control, arms in config:
        parent = bank.components(source)
        matrices = [(k, z) for k, z in bank.matrices.items() if z in ZONES[area]]
        if len(matrices) != (42 if area == "yolo" else 53):
            raise ValueError("Unexpected number of matrices")
        if test:
            counts = Counter()
            for k, z in matrices:
                shape = bank.entries[k]["shape"]
                init = initial(parent[k], ref[k], shape)
                pieces, _ = measure(init, parent[k], shape, None)
                for values in pieces.values():
                    if (
                        values["changed_codes"]
                        or values["changed_values"]
                        or values["different_final_code"]
                        or values["before_sse"] != values["after_sse"]
                    ):
                        raise ValueError("Baseline not recovered")
                    counts[z] += values["n"]
            print("No-change reference", source, dict(counts), flush=True)
            continue
        for seed in plan.SEEDS:
            saved = {}
            controls = {}
            for arm in (control, *[a for a in arms if a != control]):
                audit = evidence[seed, arm]
                fit = read(root / "fits" / (audit["tag"] + ".json"))
                if (
                    read(root / "models" / audit["tag"] / "model.json")["qms"]
                    != audit["qms"]
                ):
                    raise ValueError("Trained file changed")
                active = bank.components(fit["key"])
                by_region = defaultdict(Counter)
                totals = defaultdict(Counter)
                for k, z in matrices:
                    shape = bank.entries[k]["shape"]
                    init = initial(parent[k], ref[k], shape)
                    buckets, q = measure(init, active[k], shape, saved.get(k))
                    if arm == control:
                        saved[k] = q
                    for bucket, values in buckets.items():
                        by_region[z, bucket].update(values)
                        totals[z].update(values)
                for z, counts in totals.items():
                    if area == "yolo":
                        a = audit["totals"]
                        expected = (a["parameters"], a["codes"], a["effective_weights"])
                        for k in ("before_sse", "after_sse", "teacher_energy"):
                            if not math.isclose(
                                counts[k], a[k], rel_tol=1e-10, abs_tol=1e-12
                            ):
                                raise ValueError(
                                    ("W8 error mismatch", k, counts[k], a[k])
                                )
                    else:
                        a = audit["regions"][z]
                        expected = (a["count"], a["changed_codes"], a["changed_values"])
                    if (
                        counts["n"],
                        counts["changed_codes"],
                        counts["changed_values"],
                    ) != expected:
                        raise ValueError(("Independent count mismatch", arm, seed, z))
                for (z, bucket), counts in sorted(by_region.items()):
                    rank, code, span, cell = bucket
                    if arm == control:
                        controls[z, bucket] = counts
                    base = controls[z, bucket]
                    if (
                        counts["both"] + counts["only_control"] != base["changed_codes"]
                        or counts["n"] != base["n"]
                    ):
                        raise ValueError("Paired counts are inconsistent")
                    rows.append(
                        dict(
                            tag=audit["tag"],
                            seed=seed,
                            arm=arm,
                            control=control,
                            zone=z,
                            rank=rank,
                            code=code,
                            width=span,
                            cell=cell,
                            **counts,
                        )
                    )
                print(
                    audit["tag"],
                    sum(a["changed_codes"] for a in totals.values()),
                    flush=True,
                )
    if test:
        return
    out = SHARE / category / "data" / "transitions.csv"
    save_table(out, rows)
    write(
        out.with_suffix(".json"),
        {
            "model": area,
            "study": sha(DOC),
            "code": sha(Path(__file__)),
            "audit": sha(root / "audit.json"),
            "results": sha(out),
            "source_models": len(evidence),
            "cells": CELLS,
            "rows": len(rows),
            "observations": sum(r["n"] for r in rows),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("area", choices=tuple(ZONES))
    p.add_argument("--check-parents", action="store_true")
    args = p.parse_args()
    run(args.area, args.check_parents)
