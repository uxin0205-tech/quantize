"""Paired S16 bootstrap with one shared draw per original BBAT source or MLB image."""

import argparse
import json
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from faster_coco_eval import COCOeval_faster

from archive import HERE, model, setup_env
from s16_integer import S16
from score_integer import rows_to_units

ROOT = HERE / "runs/s16"


@torch.inference_mode()
def infer(fp, integer, split):
    from metrics import batches, images_for, rows_for

    result = [[], []]
    lut = (torch.arange(256, dtype=torch.float32) / 255).cuda()
    for batch in batches(images_for(split), 8):
        pixels = torch.from_numpy(np.stack([x[0] for x in batch])).cuda()
        meta = [(g, r) for _, g, r in batch]
        head = fp(lut[pixels.long()], task="detect")["detect"]
        x = head[1]["one2one"]["feats"]
        y = rows_to_units(integer(pixels, tasks=("pose",))["pose"])
        result[0].extend(rows_for(fp.pose_head, [(x, head[0].cpu().numpy(), meta)]))
        result[1].extend(rows_for(lambda a: a, [([y], [None] * len(batch), meta)]))
    return result


class Matches:
    """COCO area=all, one category. Reuse image matches during paired resampling."""

    def __init__(self, rows, field):
        import metrics

        # Retain the exact COCO input built by the project's AP routine.
        with patch.object(metrics, "coco_bbox_ap", self.capture):
            metrics.ap(rows, field)
        if len(self.images) != len(rows):
            raise ValueError("Unexpected per-image evaluation layout")

    def capture(self, ground, predictions, ids, category_id):
        with redirect_stdout(StringIO()):
            det = ground.loadRes(predictions)
        ev = COCOeval_faster(
            ground,
            det,
            "bbox",
            separate_eval=True,
            print_function=lambda *args: None,
        )
        ev.params.imgIds = ids
        ev.params.catIds = [category_id]
        ev.params.areaRng = ev.params.areaRng[:1]
        ev.params.areaRngLbl = ["all"]
        ev.params.maxDets = [100]
        ev.evaluate()
        self.ev = ev
        self.images = list(ev._evalImgs_cpp)
        if len(self.images) != len(ids):
            raise ValueError("Incorrect COCO per-image membership")

    def __call__(self, idx):
        ev = self.ev
        ev._paramsEval.imgIds = list(range(1, len(idx) + 1))
        ev._evalImgs_cpp = [self.images[i] for i in idx]
        ev.accumulate()
        values = np.asarray(ev.eval["precision"])
        if values.size != 1010 or values.min() < 0:
            raise ValueError("Unexpected COCO precision aggregation")
        return float(values.mean() * 100)


def compare(split, rows, draws, rng):
    from metrics import ap
    from paired import fractions, measure
    from samples import group

    bbat = split == "formal-val"
    fields = ["ball", "bat"] if bbat else ["ball"]
    runs = ["val_weights", "formal_mix18"] if bbat else ["test_fp", "test_mix18"]
    units = defaultdict(list)
    for i, (a, b) in enumerate(zip(*rows, strict=True)):
        name = a["image"]
        if name != b["image"] or a["balls"] != b["balls"] or a["bats"] != b["bats"]:
            raise ValueError("Unpaired predictions")
        units[group(name) if bbat else name].append(i)
    blocks = list(units.values())
    if len(blocks) != (258 if bbat else 408):
        raise ValueError("Wrong source partition")
    counts = [np.array([measure(r, "joint", 0.275) for r in case]) for case in rows]
    matches = [[Matches(case, f) for f in fields] for case in rows]

    def score(idx):
        result = []
        for tally, scorers in zip(counts, matches, strict=True):
            f1 = fractions(tally[idx].sum(0, keepdims=True), bbat)[0] * 100
            result.append([*[fn(idx) for fn in scorers], *f1])
        return np.asarray(result)

    base = score(list(range(len(rows[0]))))
    for i, run in enumerate(runs):
        v = json.loads((ROOT / run / "scores.json").read_text())["results"]
        if i == 0:
            v = v["fp"]
        expected = [v[f + "_ap"]["AP50_95"] for f in fields] + [
            v[f]["f1"] for f in fields
        ]
        if bbat:
            expected.append(v["points"]["point10"] / v["points"]["visible"])
        if not np.allclose(base[i], np.array(expected) * 100, rtol=0, atol=1e-7):
            raise ValueError((split, run, base[i], expected))
    results = []
    for j in range(draws):
        ids = [
            i for g in rng.integers(len(blocks), size=len(blocks)) for i in blocks[g]
        ]
        v = score(ids)
        if not j:
            # Also validate the faster path on a draw with repeated image IDs.
            for i, case in enumerate(rows):
                sample = [case[k] for k in ids]
                for col, field in enumerate(fields):
                    if abs(ap(sample, field)["AP50_95"] * 100 - v[i, col]) > 1e-7:
                        raise ValueError("Resampled AP differs from official evaluator")
        results.append(v[1] - v[0])
        if j == 0 or (j + 1) % 200 == 0:
            print(split, j + 1, "draws", flush=True)
    low, high = np.percentile(results, [2.5, 97.5], axis=0)
    names = (
        [f + "_AP" for f in fields]
        + [f + "_F1" for f in fields]
        + (["endpoint_percent"] if bbat else [])
    )
    return {
        "unit": "BBAT source" if bbat else "MLB image",
        "units": len(units),
        "images": len(rows[0]),
        "mixed_minus_fp": {
            name: {"difference": b - a, "paired_percentile_95": [l, h]}
            for name, a, b, l, h in zip(names, *base, low, high, strict=True)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1219)
    p.add_argument("--out", type=Path, default=ROOT / "paired_s16.json")
    args = p.parse_args()
    if args.draws < 1 or args.out.exists():
        p.error("Supply a positive draw count and a new output path")
    setup_env("s16")
    fp = model("s16")
    net = S16(HERE / "release/s16/weights/mixed")
    captures = {split: infer(fp, net, split) for split in ("formal-val", "test")}
    del fp, net
    torch.cuda.empty_cache()
    rng = np.random.default_rng(args.seed)
    results = {"draws": args.draws, "seed": args.seed}
    for split, rows in captures.items():
        results[split] = compare(split, rows, args.draws, rng)
    with args.out.open("x") as file:
        json.dump(results, file, indent=2, allow_nan=False)
    print(results)


if __name__ == "__main__":
    main()
