"""Measure interaction of data-dependent feature and operand coding with fixed weights."""

import argparse
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from region_layout import read, write

from .combined_data import MAIN, NAME, NAMES, ROOT, WEIGHTS, deployed
from .combined_package import verified
from .combined_paired import differences, interactions
from .combined_study import verify
from .data import digest
from .dev import BASE
from .m04_data import TAG, prepare
from .m04_external import DRAWS, ORIGIN, SEED, crowd, infer, video
from .m04_secondary import corroborate, paired
from .package import verify_bundle
from .resident_build import OUT
from .resident_measure import load

CONTROL = "m04-resident"
TRANSFER = ROOT / "transfer"
REPLAYS = {BASE: BASE, **{w + "_base": k for w, (p, k) in WEIGHTS.items() if p == MAIN}}
OTHERS = {
    "secondary": {"w5447_input": "balanced"},
    "low_transfer": {"w2338_base": "nl_x"},
    "extension": {"w2228_base": "qh_x", "w5447_feature": "cap9_5"},
}


def models():
    return {BASE: (CONTROL, "w8", BASE), **{k: (NAME, k, k) for k in NAMES}}


def checks():
    return {
        NAME: verified(),
        CONTROL: verify_bundle(CONTROL, OUT),
        "decision": digest(ROOT / "locked.json"),
    }


def compare_data(previous, observed, split, names):
    path = MAIN / previous / split
    doc = read(path / "results.json")
    if doc["prediction_digest"] != digest(path / "predictions.npz"):
        raise ValueError("Changed external predictions")
    with np.load(path / "predictions.npz", allow_pickle=False) as base:
        for key in ("top2", "image_person"):
            if not np.array_equal(base[key], observed[key]):
                raise ValueError(("Different subjects", split, previous))
        for k, name in names.items():
            for f in ("xy", "selected", "score"):
                if not np.array_equal(base[name + "__" + f], observed[k + "__" + f]):
                    raise ValueError(("Different replay", split, k, f))


def verify_people(data):
    positions = read(MAIN / "secondary/cli.json")["locations"]
    cases = read(ROOT / "verified.json")["cases"]
    for k in NAMES:
        observed = {
            f: hashlib.sha256(data[k + "__" + f][positions].tobytes()).hexdigest()
            for f in ("xy", "selected", "score")
        }
        if cases[k]["real"] != observed:
            raise ValueError(("Real people differ from CLI audit", k))


def arms(data, pred):
    out = {}
    for k in NAMES:
        name = k.split("_")[0] + "_base"
        d = np.linalg.norm(pred[k][:, 7:11] - pred[name][:, 7:11], axis=-1)
        confident = data[name + "__score"][:, 7:11] >= 16384
        out[k] = {
            "control": name,
            "points": d.size,
            "p95": float(np.quantile(d, 0.95)),
            "over10": int((d > 10).sum()),
            "confident_points": int(confident.sum()),
            "confident_over10": int(((d > 10) & confident).sum()),
        }
    return out


def effects(doc, data, pred, ids):
    gt = np.stack([s["gt"] for s in ids])
    valid = gt[..., 2] > 0
    side = np.array([s["side"] for s in ids])[:, None]
    _, index = np.unique(data["image_person"][:, 0], return_inverse=True)
    denom = np.bincount(index, weights=valid.sum(1))
    count = {}
    for k in NAMES:
        ok = np.linalg.norm(pred[k][:, 5:17] - gt[..., :2], axis=-1) / side <= 0.1
        count[k] = np.bincount(index, weights=(ok & valid).sum(1))
        if (
            abs(
                100 * count[k].sum() / denom.sum()
                - doc["groups"]["all"]["scores"][k]["PCK10"]
            )
            > 1e-8
        ):
            raise ValueError("Different PCK denominator")
    out = {}
    for w, (plus, minus) in interactions().items():
        change = sum(count[k] for k in plus) - sum(count[k] for k in minus)
        draws = []
        rng = np.random.default_rng(SEED)
        for _ in range(DRAWS // 50):
            ix = rng.integers(len(denom), size=(50, len(denom)))
            draws.extend(100 * change[ix].sum(-1) / denom[ix].sum(-1))
        out[w] = {
            "plus": plus,
            "minus": minus,
            "delta": float(100 * change.sum() / denom.sum()),
            "paired_percentile_95": np.percentile(draws, [2.5, 97.5]).tolist(),
        }
    return out


def validate(split, sums, cross=False):
    path = TRANSFER / split
    doc = read(path / "results.json")
    ref = read(MAIN / ("transfer_" + split) / "results.json")
    if (
        doc["bundles"] != sums
        or doc["rgb_sha256"] != ref["rgb_sha256"]
        or doc["people"] != ref["people"]
        or doc["source"] != digest(ORIGIN / "transfer.py")
        or doc["prediction_digest"] != digest(path / "predictions.npz")
        or doc["replayed"] != REPLAYS
        or doc["policies"] != {k: list(v) for k, v in models().items()}
    ):
        raise ValueError("Transfer version mismatch")
    scans = doc["scan_saturations_updates"]
    if set(scans) != set(models()) or any(
        sum(v for _, v in s) != 847872 * doc["people"] or any(x for x, _ in s)
        for s in scans.values()
    ):
        raise ValueError("Scan saturation or incomplete transfer")
    with np.load(path / "predictions.npz", allow_pickle=False) as data:
        corroborate(doc, data, split, REPLAYS)
        if split == "video":
            verify_people(data)
        if cross:
            for previous, names in OTHERS.items():
                compare_data(previous, data, split, names)
    if split == "video":
        if (
            doc["frames"] != 294
            or set(doc["arms"]) != set(NAMES)
            or any(
                item["points"] != 4828 or item["confident_over10"] > item["over10"]
                for item in doc["arms"].values()
            )
        ):
            raise ValueError("Missing arms")
    else:
        if any(doc[f] != ref[f] for f in ("annotations", "images", "seed", "draws")):
            raise ValueError("Different evaluation set")
        scores = doc["groups"]["all"]
        if set(doc["paired"]) != {a + "_minus_" + b for a, b in differences()}:
            raise ValueError("Unmatched comparisons")
        for k, r in doc["paired"].items():
            a, b = r["candidate"], r["control"]
            delta = scores["scores"][a]["PCK10"] - scores["scores"][b]["PCK10"]
            if (
                abs(delta - r["delta"]) > 1e-8
                or abs(100 * (r["gained"] - r["lost"]) / scores["points"] - delta)
                > 1e-8
                or k != a + "_minus_" + b
            ):
                raise ValueError(("Unpaired PCK", k))
        for w, (plus, minus) in interactions().items():
            delta = sum(scores["scores"][k]["PCK10"] for k in plus) - sum(
                scores["scores"][k]["PCK10"] for k in minus
            )
            if abs(delta - doc["interactions"][w]["delta"]) > 1e-8:
                raise ValueError(("Different interaction", w))
    return doc


@torch.inference_mode()
def main(splits):
    verify()
    sums = checks()
    TRANSFER.mkdir(exist_ok=True)
    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples, crowd_samples

    cv2.setNumThreads(1)
    for split in splits:
        if (TRANSFER / split).exists():
            validate(split, sums)
            continue
        nets = {BASE: load(TAG, OUT / CONTROL, ("w8", BASE, None), BASE, True)}
        nets.update({k: deployed(k)[0] for k in NAMES})
        print("Loaded", split, len(nets), flush=True)
        with TemporaryDirectory(dir=TRANSFER) as tmp:
            path = Path(tmp) / "evaluation"
            path.mkdir()
            samples = ball_samples() if split == "video" else crowd_samples(split)
            doc, data, pred, ids = infer(nets, samples, path)
            corroborate(doc, data, split, REPLAYS)
            if split == "video":
                verify_people(data)
                video(doc, data, pred, ids)
                doc["arms"] = arms(data, pred)
            else:
                crowd(doc, data, pred, ids, split)
                paired(doc, data, pred, ids, [(b, a) for a, b in differences()])
                doc["interactions"] = effects(doc, data, pred, ids)
            doc.update(
                bundles=sums, policies=models(), source=digest(ORIGIN / "transfer.py")
            )
            write(path / "results.json", doc)
            path.rename(TRANSFER / split)
        validate(split, sums)
        print("Verified", split, len(ids), flush=True)
        del nets, data, pred, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("video", "val", "test"))
    main(p.parse_args().splits)
