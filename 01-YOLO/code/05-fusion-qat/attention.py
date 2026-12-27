"""Do the fixed YOLO teacher masks give more training mass to annotated people?"""

import hashlib
import os
from collections import Counter

import numpy as np
import torch

from adaptive.data import targets
from archive import setup_env
from final06.protocol import read, sha, write
from integer_ops import ONE

from .labels import CAL, official
from .neck import CACHE, training_records
from .plan import BATCH, HOLDOUT, TRAIN, YOLO


def location(objects, height, width, stride):
    x = (np.arange(width) + 0.5) * stride
    y = (np.arange(height) + 0.5) * stride
    mask = np.zeros((height, width), dtype=bool)
    for xc, yc, w, h, kind in objects:
        if kind != 0 or min(w, h) <= 0:
            raise ValueError("Invalid normalized person label")
        mask |= (np.abs(x - xc) <= w / 2)[None, :] & (np.abs(y - yc) <= h / 2)[:, None]
    return mask


def share(logits, positive):
    h, w = logits.shape
    prob = (torch.from_numpy(logits).float() / ONE).sigmoid().square()
    mask = 0.5 + 0.5 * (prob + 1e-6) / (prob.mean() + 1e-6)
    direct = mask.double().numpy()
    rolled = np.roll(direct, (h // 2, w // 2), axis=(0, 1))
    if (
        not np.array_equal(np.sort(direct, axis=None), np.sort(rolled, axis=None))
        or abs(direct.mean() - 1) > 2e-5
    ):
        raise ValueError("Negative control did not preserve the weight distribution")

    def mass(x):
        return float(100 * x[positive].sum() / x.sum())

    return {
        "uniform_pct": float(100 * positive.mean()),
        "teacher_pct": mass(direct),
        "rolled_pct": mass(rolled),
        "peak": float(direct.max()),
        "ess_pct": float(100 * (direct.sum() ** 2) / (h * w * np.square(direct).sum())),
        "empty": int(not positive.any()),
    }


def analyze():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("This is an offline CPU diagnostic")
    setup_env("s16")
    import cv2
    from metrics import batches

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    samples, identity = training_records()
    samples = official(samples, identity)
    index = read(CACHE / "index.json")
    if index["source"] != identity["image_digest"]:
        raise ValueError("Different training population")
    manifest = hashlib.sha256()
    measured = []
    for partition, items in (
        ("train", samples["person"][:TRAIN]),
        ("check", samples["person"][TRAIN:]),
    ):
        count = 0
        for group, rec in zip(
            batches(items, BATCH), index["samples"][partition], strict=True
        ):
            if rec["images"] != [meta["image"] for _, g, meta in group]:
                raise ValueError("Different training order")
            path = CACHE / rec["file"]
            if sha(path) != rec["sha256"]:
                raise ValueError(path)
            targets_per_image, _ = targets("person", [(g, m) for rgb, g, m in group])
            with np.load(path, allow_pickle=False) as f:
                if "rgb" in f:
                    np.testing.assert_array_equal(
                        np.stack([r[0] for r in group]), f["rgb"]
                    )
                for i, objects in enumerate(targets_per_image):
                    _, h, w = group[i][0].shape
                    manifest.update(
                        np.array([len(objects), w, h], dtype="<i8").tobytes()
                    )
                    manifest.update(np.array(objects, dtype="<f8").tobytes())
                    for j, stride in enumerate((8, 16, 32)):
                        a = f["l" + str(j)][i]
                        if a.shape != (h // stride, w // stride):
                            raise ValueError("Cropped feature or unexpected stride")
                        mask = location(objects, *a.shape, stride)
                        measured.append(
                            {
                                "subset": partition,
                                "level": "P" + str(3 + j),
                                "image": count,
                                "n": len(objects),
                                **share(a, mask),
                            }
                        )
                    count += 1
        if count != len(items):
            raise ValueError("Incomplete coverage")
    table = []
    for subset, n in (("train", TRAIN), ("check", HOLDOUT)):
        for level in ("P3", "P4", "P5", "all"):
            data = [
                row
                for row in measured
                if row["subset"] == subset and (level == "all" or row["level"] == level)
            ]
            if len(Counter(r["image"] for r in data)) != n:
                raise ValueError("Training coverage")
            row = {
                "subset": subset,
                "level": level,
                "images": n,
                "empty_maps": sum(r["empty"] for r in data),
                "maps": len(data),
            }
            for k in ("uniform_pct", "teacher_pct", "rolled_pct", "ess_pct", "peak"):
                row[k] = float(np.mean([r[k] for r in data]))
            table.append(row)
            print(
                subset,
                level,
                *(
                    round(row[k], 3)
                    for k in ("uniform_pct", "teacher_pct", "rolled_pct", "ess_pct")
                ),
            )
    write(
        YOLO / "mask.json",
        {
            "rows": table,
            "targets_sha256": manifest.hexdigest(),
            "source": identity["image_digest"],
            "cache": sha(CACHE / "index.json"),
            "labels": sha(CAL / "labels.json"),
            "one": ONE,
            "note": "Post hoc. Centers of cells within the union of labeled boxes. Equal weight per image and per level. No mask was learned from these labels.",
        },
    )


if __name__ == "__main__":
    analyze()
