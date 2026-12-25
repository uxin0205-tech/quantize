"""Pair archived test predictions across distinct M04 deployment experiments.

All jobs use the same crops. Reconstruct the test denominators and verify every
profile against its published point estimate and interval relative to W8.
"""

from functools import cache

import cv2
import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .m04_external import DRAWS, SEED

ROOT = study(TAG)


@cache
def source(folder):
    path = folder / "predictions.npz"
    doc = read(folder / "results.json")
    if doc["prediction_digest"] != digest(path):
        raise ValueError(("Transfer predictions changed", folder))
    return doc


def truth(path, order):
    """Reconstruct inverse crop affine maps without re-reading any photographs."""
    raw = read(path)
    people = {(a["image_id"], a["id"]): a for a in raw["annotations"]}
    if len(order) != 29122 or len(np.unique(order, axis=0)) != len(order):
        raise ValueError("Missing or repeated person")
    gt = []
    transforms = []
    sizes = []
    for key in order:
        a = people[tuple(key)]
        x, y, w, h = a["bbox"]
        s = min(192 / w, 256 / h) / 1.25
        m = np.array(
            [[s, 0, 96 - (x + w / 2) * s], [0, s, 128 - (y + h / 2) * s]], np.float64
        )
        transforms.append(cv2.invertAffineTransform(m))
        sizes.append(max(w, h))
        gt.append(np.array(a["keypoints"], np.float32).reshape(-1, 3)[:12])
    return np.stack(gt), np.array(sizes)[:, None], transforms


class Crowd:
    def __init__(self):
        ref = ROOT / "transfer_test"
        doc = source(ref)
        file = (
            PROJECT.parent
            / "mambapose/data/crowdpose/annotations/mmpose_crowdpose_test.json"
        )
        if digest(file) != doc["annotations"]:
            raise ValueError("Ground truth changed")
        with np.load(ref / "predictions.npz", allow_pickle=False) as arr:
            self.order = arr["image_person"]
            self.top = arr["top2"]
        gt, self.sides, self.mats = truth(file, self.order)
        self.xy = gt[..., :2]
        self.valid = gt[..., 2] > 0
        self.points = int(self.valid.sum())
        ims, self.index = np.unique(self.order[:, 0], return_inverse=True)
        self.denom = np.bincount(self.index, weights=self.valid.sum(1))
        if (self.points, len(ims)) != (260523, 8000) or not self.denom.min() > 0:
            raise ValueError("CrowdPose denominator mismatch")
        self.test = {}
        self.hits = {}
        self.per_image = {}
        self.reference = doc

    def gather(self, folder, names):
        d = source(folder)
        for k in ("rgb_sha256", "people", "annotations", "images", "draws", "seed"):
            if d[k] != self.reference[k]:
                raise ValueError(("Different input protocol", k))
        if (d["draws"], d["seed"]) != (DRAWS, SEED):
            raise ValueError("Different resampling protocol")
        with np.load(folder / "predictions.npz", allow_pickle=False) as data:
            if not np.array_equal(
                self.order, data["image_person"]
            ) or not np.array_equal(self.top, data["top2"]):
                raise ValueError("Unpaired person order or top two")
            for target, key in names.items():
                if target in self.hits:
                    raise ValueError("Duplicate target")
                v = d["groups"]["all"]["scores"][key]
                inp = data[key + "__xy"].astype(np.float32) / 128
                out = np.stack(
                    [
                        cv2.transform(x[None], m)[0]
                        for x, m in zip(inp, self.mats, strict=True)
                    ]
                )
                hits = (
                    np.linalg.norm(out[:, 5:17] - self.xy, axis=-1) / self.sides <= 0.1
                ) & self.valid
                self.per_image[target] = np.bincount(self.index, weights=hits.sum(1))
                self.hits[target] = hits[self.valid]
                if abs(100 * self.hits[target].mean() - v["PCK10"]) > 1e-9:
                    raise ValueError(("Test score changed", target))
                self.test[target] = v

    def resample(self, names):
        if len(names) != len(set(names)) or set(names) != set(self.per_image):
            raise ValueError("Membership mismatch")
        # Integer-valued counts stay exactly representable in double precision.
        rng = np.random.default_rng(SEED)
        n = len(self.denom)
        mult = np.empty((DRAWS, n))
        for row in mult:
            row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
        totals = np.stack([self.per_image[k] for k in names])
        scores = 100 * (totals @ mult.T) / (mult @ self.denom)
        for key, row in zip(names, scores, strict=True):
            v = self.test[key]
            old = self.hits[names[0]]
            now = self.hits[key]
            if (v["lost"], v["gained"]) != (
                int((old & ~now).sum()),
                int((now & ~old).sum()),
            ) or not np.allclose(
                v["interval10"],
                np.percentile(row - scores[0], [2.5, 97.5]),
                rtol=0,
                atol=1e-9,
            ):
                raise ValueError(("Different W8 reference or draw order", key))
        return scores


def comparisons(scores):
    """For i > j, the stored result is profile i minus profile j."""
    if scores.shape[1] != DRAWS or not np.isfinite(scores).all():
        raise ValueError("Incomplete draw matrix")
    return np.vstack(
        [
            np.percentile(row - scores[:i], [2.5, 97.5], axis=1).T
            for i, row in enumerate(scores)
            if i
        ]
    )


def interval(bands, a, b):
    if a == b:
        return np.zeros(2)
    i, j = max(a, b), min(a, b)
    v = bands[i * (i - 1) // 2 + j]
    return v if i == a else -v[::-1]


def exercise():
    trials = Crowd()
    folder = ROOT / "transfer_test"
    names = list(trials.reference["groups"]["all"]["scores"])
    if names[0] != BASE:
        raise ValueError("Expected integer comparator")
    trials.gather(folder, {k: k for k in names})
    sub = ROOT / "secondary/test"
    selected = ["balanced", "compact", "small", "range8", "range16", "a8"]
    trials.gather(sub, {k: k for k in selected})
    names += selected
    observed = trials.resample(names)
    bands = comparisons(observed)
    for j in range(len(names)):
        for i in range(len(names)):
            if not np.allclose(
                interval(bands, i, j),
                np.percentile(observed[i] - observed[j], [2.5, 97.5]),
                rtol=0,
                atol=1e-9,
            ):
                raise ValueError("Incorrect cross-study interval")
    tests = 0
    for row in source(sub)["paired"].values():
        a, b = row["candidate"], row["control"]
        if a in names and b in names:
            tests += 1
            if not np.allclose(
                row["paired_percentile_95"],
                interval(bands, names.index(a), names.index(b)),
                rtol=0,
                atol=1e-9,
            ):
                raise ValueError("Archived pair disagrees")
    print(
        len(names),
        "test profiles",
        len(bands),
        "unique contrasts",
        tests,
        "previously computed",
    )


if __name__ == "__main__":
    exercise()
