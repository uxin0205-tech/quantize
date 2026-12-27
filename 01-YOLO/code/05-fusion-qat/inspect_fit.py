"""Reopen integer banks independently of the GPU and quantify what LSQ changed."""

import math
from pathlib import Path

import numpy as np

from bitstorage import decode_groups
from final06.protocol import ROOT, read, sha, write
from integer_ops import fixed

from .control import OUT
from .neck import bank_at
from .plan import ARMS, EPOCHS, HOLDOUT, PARENT, SEEDS, TEACHER, YOLO, name
from .stage import model


def recovered(fields, shape):
    if any(a.dtype.kind not in "iu" for a in fields.values()):
        raise ValueError("Noninteger parameter")
    x = decode_groups(fields, math.prod(shape))
    fixed_weights, frac = fixed(x, shape)
    return x["grid"], x["mult"], fixed_weights.astype(np.float64) * 2.0 ** (-frac)


def inspect(bank, parent, teacher, arm, seed):
    tag = name(arm, seed)
    _, receipt = model(tag)
    spec = bank.info(tag)
    fit = read(YOLO / "fits" / (tag + ".json"))
    metrics = fit["metrics"]
    path = YOLO / "fits" / (tag + ".npz")
    config = fit["recipe"]
    src = Path(__file__).parent
    if not (
        spec["bits"] == 4
        and spec["regions"] == ["neck"]
        and spec["sha256"] == fit["bank"]
        and spec["recipe"] == config
        and config["arm"] == arm
        and config["seed"] == seed
        and config["loader"] == sha(src / "neck.py")
        and config["script"] == sha(src / "joint.py")
        and config["protocol"] == sha(OUT / "protocol.json")
        and config["cache"] == sha(YOLO / "cache/index.json")
        and sha(path) == fit["checks"]
        and fit["steps"] == metrics["steps"] == 404
    ):
        raise ValueError((tag, "identity changed"))
    with np.load(path, allow_pickle=False) as z:
        x = z["checks"]
    if x.shape != (EPOCHS + 1, HOLDOUT, 3) or not np.isfinite(x).all():
        raise ValueError("Incomplete development observations")
    np.testing.assert_array_equal(x.mean(1), metrics["holdout"])
    compressed = bank.components(fit["key"])
    rows = []
    for k, region in bank.matrices.items():
        if region != "neck":
            if compressed[k].keys() != parent[k].keys() or any(
                not np.array_equal(v, parent[k][f]) for f, v in compressed[k].items()
            ):
                raise ValueError("Another group was changed")
            continue
        layer = bank.entries[k]
        key = layer["name"].removeprefix("graph.model.").removesuffix(".weight")
        shape = layer["shape"]
        q0, m0, w0 = recovered(parent[k], shape)
        q, m, w = recovered(compressed[k], shape)
        ref = recovered(teacher[k], shape)[2]
        counts = {"codes": int((q0 != q).sum()), "multipliers": int((m0 != m).sum())}
        if (
            metrics["per_layer"][key] != counts
            or q.min() < -8
            or q.max() > 7
            or q.size != math.prod(shape)
        ):
            raise ValueError((tag, key, counts, metrics["per_layer"][key]))
        rows.append(
            {
                "matrix": key,
                "group_width": q.shape[1],
                "parameters": q.size,
                "groups": m.size,
                **counts,
                "effective_weights": int((w0 != w).sum()),
                "at_limits": int(((q == -8) | (q == 7)).sum()),
                "zero": int((q == 0).sum()),
                "before_sse": float(((w0 - ref) ** 2).sum()),
                "after_sse": float(((w - ref) ** 2).sum()),
                "teacher_energy": float((ref**2).sum()),
            }
        )
    totals = {
        k: sum(r[k] for r in rows)
        for k in rows[0]
        if k not in ("matrix", "group_width")
    }
    if (
        len(rows) != 42
        or totals["parameters"] != 7416064
        or totals["codes"] != metrics["changed_codes"]
        or totals["multipliers"] != metrics["changed_multipliers"]
        or (totals["multipliers"] == 0) != (arm == "weight")
    ):
        raise ValueError("Unexpected matrix audit")
    return {
        "tag": tag,
        "arm": arm,
        "seed": seed,
        "steps": fit["steps"],
        "matrix_count": len(rows),
        "train_weight": arm != "scale",
        "train_step": arm != "weight",
        "qms": receipt["qms"],
        "qms_bytes": receipt["bytes"],
        "fit": sha(YOLO / "fits" / (tag + ".json")),
        "curves": metrics["holdout"],
        "totals": totals,
        "layers": rows,
    }


def main():
    ledger = read(OUT / "train-queue.json")
    if not (
        len(ledger["jobs"]) == 30
        and all(
            j["status"] == "done" and j["sha256"] == sha(ROOT / j["result"])
            for j in ledger["jobs"]
        )
    ):
        raise ValueError("Training is incomplete")
    if read(ROOT / "runs/s16/adaptive/bank/z1fp/spec.json")["bits"] != 6:
        raise ValueError("Unexpected ball-head precision")
    bank = bank_at()
    parent, teacher = bank.components(PARENT), bank.components(TEACHER)
    fits = []
    for arm in ARMS:
        for seed in SEEDS:
            row = inspect(bank, parent, teacher, arm, seed)
            fits.append(row)
            t = row["totals"]
            print(
                row["tag"],
                t["codes"],
                t["multipliers"],
                t["effective_weights"],
                row["curves"][-1][0],
                flush=True,
            )
    if (
        len({x["qms"] for x in fits}) != 15
        or len({tuple(x["curves"][0]) for x in fits}) != 1
    ):
        raise ValueError("Repeated bundle or unequal initialization")
    write(YOLO / "audit.json", {"train_plan": ledger["plan"], "fits": fits})


if __name__ == "__main__":
    main()
