"""Diagnostic recall by apparent object size in actual network input pixels."""

import math

import numpy as np
import torch

from archive import setup_env
from region_layout import read, write
from score_integer import rows_to_units

from .data import digest, study
from .dev import BASE
from .selection import verify_ledgers

SIZE_BINS = (8, 12, 20)
PARTS = {
    "bbat": "formal-val",
    "mlb": "test",
    "mlb_val": "val",
    "mlb_A": "A",
    "mlb_B": "B",
}
LEVELS = (0.50, 0.75)


def match(row, thr):
    from metrics import score

    overlap = score.__globals__["iou"]
    gt = row["balls"]
    remaining = set(range(len(gt)))
    passed = np.zeros(len(gt), dtype=bool)
    for obj in sorted(row["ball"], key=lambda p: -p["confidence"]):
        if obj["confidence"] < 0.275 or not remaining:
            break
        value, idx = max((overlap(gt[i], obj["bbox"]), i) for i in remaining)
        if value >= thr:
            passed[idx] = True
            remaining.remove(idx)
    return passed


def counts(hit, ref, sizes):
    if hit.shape != ref.shape or sizes.shape != hit.shape:
        raise ValueError("Unaligned targets")
    bins = np.digitize(sizes, SIZE_BINS)

    def summarize(mask):
        return {
            "gt": int(mask.sum()),
            "matched": int(hit[mask].sum()),
            "lost": int((mask & ref & ~hit).sum()),
            "recovered": int((mask & ~ref & hit).sum()),
        }

    return {
        label: summarize(bins == i)
        for i, label in enumerate(("lt8", "8to12", "12to20", "ge20"))
    }


def unique_images(split, ids):
    from metrics import images_for
    from samples import group

    records = {
        p.name: (digest(p), digest(label), group(p.name))
        for p, label, _ in images_for(split)
    }
    seen = {}
    keep = []
    for idx, name in enumerate(ids):
        content, label, src = records[name]
        if content not in seen:
            keep.append(idx)
        if seen.setdefault(content, (label, src)) != (label, src):
            raise ValueError("Identical image with different source or label")
    return keep


def unique_metrics(rows, keep):
    from metrics import ap, ball, bat
    from screen import ordered

    rows = [rows[i] for i in keep]
    points = ordered(rows)
    return {
        "images": len(rows),
        "ball_AP": ap(rows, "ball")["AP50_95"] * 100,
        "ball_F1": ball(rows, 0.275)["f1"] * 100,
        "bat_AP": ap(rows, "bat")["AP50_95"] * 100,
        "bat_F1": bat(rows)["f1"] * 100,
        "endpoints": points["point10"] * 100 / points["visible"],
    }


def evaluate(keys, split, name):
    from metrics import ap, batches, images_for, rows_for

    meta = [
        [(g, item) for _, g, item in batch] for batch in batches(images_for(split), 8)
    ]
    ids = [r["image"] for batch in meta for g, r in batch]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated filename")
    sizes = np.array(
        [
            math.sqrt((x2 - x1) * (y2 - y1) * g[0] * g[1])
            for batch in meta
            for g, r in batch
            for x1, y1, x2, y2 in r["balls"]
        ]
    )
    marks = {}
    keep = unique_images(split, ids) if name == "bbat" else None
    data = {
        "images": len(ids),
        "gt": len(sizes),
        "median": float(np.median(sizes)),
        "recall": {},
    }
    for key in keys:
        folder = study("s16") / "formal" / key / name
        doc = read(folder / "scores.json")
        truth = doc["results"]
        with np.load(folder / "pose.npz", allow_pickle=False) as f:
            preds = [
                (
                    [rows_to_units(torch.from_numpy(f[str(i)]))],
                    [None] * len(batch),
                    batch,
                )
                for i, batch in enumerate(meta)
            ]
        rows = rows_for(lambda xs: xs, preds)
        if (
            len(rows) != truth["images"]
            or len(sizes) != truth["ball"]["gt"]
            or [r["image"] for r in rows] != ids
        ):
            raise ValueError("Changed image or object membership")
        if abs(ap(rows, "ball")["AP50_95"] - truth["ball_ap"]["AP50_95"]) > 1e-9:
            raise ValueError("Official AP mismatch")
        scores = {
            thr: np.concatenate([match(row, thr) for row in rows]) for thr in LEVELS
        }
        if int(scores[0.5].sum()) != truth["ball"]["tp"]:
            raise ValueError("Official match count mismatch")
        marks[key] = scores
        if keep is not None:
            data.setdefault("unique", {})[key] = unique_metrics(rows, keep)
    for key, hits in marks.items():
        data["recall"][key] = {
            str(thr): counts(y, marks[BASE][thr], sizes) for thr, y in hits.items()
        }
    print(name, len(ids), len(sizes), data["median"], flush=True)
    return data


def main():
    setup_env("s16")
    root = study("s16")
    lock = verify_ledgers("s16")
    out = {"cut_points_px": SIZE_BINS, "threshold": 0.275}
    for name, split in PARTS.items():
        out[name] = evaluate(lock["formal_keys"], split, name)
    write(root / "sizes.json", out)


if __name__ == "__main__":
    main()
