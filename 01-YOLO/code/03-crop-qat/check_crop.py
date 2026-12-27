"""CPU only. Fit T6 projections on cached COCO train crops, withholding entire images.

This is a post-hoc mechanism test. It never evaluates a new detector on COCO val.
"""

import os
from collections import defaultdict
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bitstorage import decode_groups
from final06.protocol import ROOT, read, sha, write
from final06.system_catalog import write_csv
from final06.system_eval import HERE, LABELS
from integer_ops import ONE
from research06 import yolo as y

OUT = y.ROOT.parent / "crop-folds"
MODES = ("both", "codes", "steps")
SPLIT_SEED = 1226
FOLDS = 4


def design():
    ref = read(y.ROOT / "box.json")
    manifest = ROOT / "runs/s16/adaptive/input_256_1221.json"
    record = read(manifest)
    people = set(record["sources"]["person"])
    # Only check metadata for overlap. No test annotations or images enter the fit.
    val = {im["file_name"] for im in read(LABELS)["images"]}
    if not (
        ref["count"] == record["per_domain"] == len(people) == y.N == 256
        and ref["features"] == sha(y.FEATURES)
        and ref["images"] == record["image_digest"]
        and ref["source"] == sha(Path(y.__file__))
        and len(val) == 5000
        and not people.intersection(val)
        and sha(LABELS) == read(HERE / "sources.json")["annotations"]
        and ref["teacher"] == y.BASE
        and ref["parent"] == y.YCOMPACT
    ):
        raise ValueError("Unverified source or data leakage")
    # Each cache row is one image, with its three strides kept together. The original
    # rectangular batching reorders images, so indices refer to the cache, not filenames.
    folds = np.random.default_rng(SPLIT_SEED).permutation(y.N).reshape(FOLDS, -1)
    return {
        "script": sha(Path(__file__)),
        "source": ref,
        "manifest": sha(manifest),
        "val_names_in_training": 0,
        "split_seed": SPLIT_SEED,
        "held_out": folds.tolist(),
        "epochs": y.EPOCHS,
        "seeds": list(y.SEEDS),
        "arms": list(y.ARMS),
        "modes": list(MODES),
        "primary": "confidence-weighted absolute error of four edges in teacher crop pixels",
        "secondary": "confidence-weighted absolute error of four edges in grid cells",
        "evaluation": "all cached top-12 proposals per stride, pooled by weight across held-out images",
        "purpose": "exploratory; frozen feature bank; not AP; do not change shipped weights",
    }


def evaluate(t, q, m, idx):
    """Return additive statistics, with identical ROI and weights for all arms."""
    pred = y.integer(t["x"][idx], q, m, t["bias"], 18)
    teacher = t["y"][idx].double() / ONE
    err = (pred.double() / ONE - teacher).abs().mean(-1)
    weight = (t["score"][idx].double() / ONE).sigmoid().square()
    weight /= weight.sum(1, keepdim=True).clamp_min(0.01)
    w, h = (teacher[..., :2] + teacher[..., 2:]).unbind(-1)
    gain = (1 / (1.25 * torch.maximum(w / 192, h / 256).clamp_min(1 / 192))).clamp(
        max=96
    )
    return np.array(
        [
            (err * gain * weight).sum().item(),
            (err * weight).sum().item(),
            weight.sum().item(),
        ]
    )


def fit(t, fields, train, seed, arm, stride, mode):
    adam = torch.optim.Adam

    def optimizer(params, **kwargs):
        q, m = params
        if mode == "codes":
            m.requires_grad_(False)
        if mode == "steps":
            q.requires_grad_(False)
        return adam([p for p in params if p.requires_grad], **kwargs)

    sliced = {
        k: v[train] if k in {"x", "y", "score", "base"} else v for k, v in t.items()
    }
    alpha = torch.from_numpy(fields["alphabet"]).float()
    with patch.object(y, "N", len(train)), patch.object(torch.optim, "Adam", optimizer):
        packed, diag = y.fit_layer(sliced, fields, alpha, seed, arm, stride)
    data = decode_groups(packed, 256)
    q, m = (torch.from_numpy(data[k]) for k in ("grid", "mult"))
    if not (
        int((q != t["q"]).sum()) == diag["code_changes"]
        and int((m != t["m"]).sum()) == diag["scale_changes"]
        and (mode != "codes" or torch.equal(m, t["m"]))
        and (mode != "steps" or torch.equal(q, t["q"]))
        and diag["steps"] == 96
        and packed["shift"].item() == 14
        and torch.all(m > 0)
        and np.array_equal(fields["alphabet"], packed["alphabet"])
    ):
        raise ValueError("Unexpected quantized parameter change")
    return q, m, diag


def main():
    torch.set_num_threads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''")
    plan = design()
    write(OUT / "plan.json", plan)
    bank = y.bank_at()
    raw = bank.components(y.YCOMPACT)
    layers = []
    with np.load(y.FEATURES, allow_pickle=False) as z:
        for i, name in enumerate(y.LAYERS):
            fields = raw[bank.names["graph.model." + name + ".weight"]]
            t = {
                k: torch.from_numpy(z[k + str(i)])
                for k in ("x", "y", "score", "base", "q", "m", "bias")
            }
            if not (
                torch.equal(y.integer(t["x"], t["q"], t["m"], t["bias"], 18), t["base"])
                and np.array_equal(decode_groups(fields, 256)["grid"], t["q"].numpy())
            ):
                raise ValueError("Cached student differs from the integer baseline")
            layers.append((8 << i, fields, t))

    rows = []
    packed = {}
    stats = defaultdict(lambda: np.zeros(3))
    for fold, indices in enumerate(plan["held_out"]):
        train = torch.tensor(sorted(set(range(y.N)) - set(indices)))
        test = torch.tensor(indices)
        if len(train) != 192 or len(test) != 64:
            raise ValueError("Image split")
        for seed, arm, mode in product(y.SEEDS, y.ARMS, MODES):
            for stride, fields, t in layers:
                q, m, diag = fit(t, fields, train, seed, arm, stride, mode)
                key = f"fold{fold}_{seed}_{arm}_{mode}_{stride}"
                packed[key + "_q"] = q.numpy()
                packed[key + "_m"] = m.numpy()
                for split, idx in (("heldout", test), ("train", train)):
                    result = evaluate(t, q, m, idx)
                    base = evaluate(t, t["q"], t["m"], idx)
                    if not (np.isfinite(result).all() and result[2] == base[2] > 0):
                        raise ValueError("Invalid projection comparison")
                    for level in (stride, "all"):
                        stats[split, level, seed, arm, mode] += result
                        if arm == "equal" and mode == "both":
                            stats[split, level, seed, "original", "fixed"] += base
                    rows.append(
                        [
                            fold,
                            seed,
                            arm,
                            mode,
                            stride,
                            split,
                            len(idx),
                            *result,
                            *base[:2],
                            diag["code_changes"],
                            diag["scale_changes"],
                        ]
                    )
        print(f"Fold {fold + 1}/4: {(fold + 1) * 27}/108", flush=True)

    if (
        len(rows) != 648
        or len(packed) != 648
        or len(stats) != 240
        or torch.cuda.is_initialized()
    ):
        raise ValueError("Missing comparisons or unexpected GPU use")
    write_csv(
        OUT / "folds.csv",
        [
            "fold",
            "seed",
            "arm",
            "mode",
            "stride",
            "split",
            "n",
            "pixel_sum",
            "grid_sum",
            "weight",
            "base_pixel_sum",
            "base_grid_sum",
            "codes_changed",
            "multipliers_changed",
        ],
        rows,
    )
    write_csv(
        OUT / "scores.csv",
        ["split", "stride", "seed", "arm", "mode", "px", "grid", "weight"],
        [[*k, v[0] / v[2], v[1] / v[2], v[2]] for k, v in stats.items()],
    )
    np.savez_compressed(OUT / "integer_heads.npz", **packed)
    write(
        OUT / "complete.json",
        {
            "plan": sha(OUT / "plan.json"),
            "fits": 108,
            "layers": 324,
            "gpu": False,
            **{
                f: sha(OUT / f)
                for f in ("folds.csv", "scores.csv", "integer_heads.npz")
            },
        },
    )


if __name__ == "__main__":
    main()
