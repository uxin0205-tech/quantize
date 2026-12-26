"""Apply the released packed 2-bit kernels to all baseball and CrowdPose transfer inputs."""

import argparse
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from region_layout import read, write

from .ans_fit import cases
from .data import digest, study
from .dev import BASE
from .m04_data import TAG, prepare
from .m04_external import ORIGIN, crowd, infer, video
from .m04_secondary import corroborate, paired
from .package import verify_bundle
from .resident_build import OUT
from .resident_measure import load
from .scale6_data import ROOT as SIX
from .scale6_design import labels as six_labels
from .scale6_package import NAME as SIX_PACK
from .scale6_paired import pairs as six_pairs
from .two_data import ROOT as TWO
from .two_data import labels as two_labels
from .two_package import NAME as TWO_PACK
from .two_paired import pairs as two_pairs

ROOT = study(TAG) / "low_transfer"
CONTROLS = {BASE: "w8", "qa0v": "qa", "t3": "t3", "compact": "compact"}
PACKED = TAG + "-resident"
SIZES = {"video": 1207, "val": 7074, "test": 29122}


def configs():
    c = cases(TAG)
    models = {name: (PACKED, m, c[m]) for name, m in CONTROLS.items()}
    for package, choices in ((TWO_PACK, two_labels()), (SIX_PACK, six_labels())):
        for name, k in choices.items():
            if name in models:
                raise ValueError("Duplicate profile")
            models[name] = (package, name, k)
    if len(models) != 41 or len({k for _, _, k in models.values()}) != 41:
        raise ValueError("Unexpected weight policies")
    return models


def pairs(models):
    names = {k: n for n, (_, _, k) in models.items()}
    return sorted(
        {
            (names[b], names[a])
            for study_pairs in (two_pairs(), six_pairs())
            for a, b in study_pairs.values()
        }
    )


def hashes():
    return {k: verify_bundle(k, OUT) for k in (PACKED, TWO_PACK, SIX_PACK)}


def compare_samples(data, models):
    loc = read(study(TAG) / "secondary/cli.json")["locations"]
    for package, r in (
        (TWO_PACK, TWO),
        (SIX_PACK, SIX),
        (PACKED, study(TAG) / "resident"),
    ):
        prior = read(r / "verified.json")
        if prior["package"] != digest(OUT / package / "SHA256SUMS"):
            raise ValueError("Changed release")
        for label, (pkg, name, _) in models.items():
            if pkg != package:
                continue
            actual = {
                f: hashlib.sha256(data[label + "__" + f][loc].tobytes()).hexdigest()
                for f in ("xy", "selected", "score")
            }
            if prior["cases"][name]["real"]["outputs"] != actual:
                raise ValueError(("Different real samples from GPU audit", name))


def validate(split, sums=None, models=None):
    if sums is None:
        sums = hashes()
    if models is None:
        models = configs()
    folder = ROOT / split
    doc = read(folder / "results.json")
    if (
        doc["people"] != SIZES[split]
        or doc["bundles"] != sums
        or doc["prediction_digest"] != digest(folder / "predictions.npz")
    ):
        raise ValueError("Altered input or release")
    base = read(study(TAG) / ("transfer_" + split) / "results.json")
    if (
        doc["rgb_sha256"] != base["rgb_sha256"]
        or doc["replayed"] != {k: models[k][2] for k in CONTROLS}
        or doc["policies"] != {k: list(v) for k, v in models.items()}
    ):
        raise ValueError("Reference identity mismatch")
    scans = doc["scan_saturations_updates"]
    if set(scans) != set(models) or any(
        sum(t for _, t in s) != 847872 * SIZES[split] for s in scans.values()
    ):
        raise ValueError("Different scan population")
    if split == "video":
        if doc["frames"] != 294 or set(doc["drift"]["w8"]) != set(models):
            raise ValueError("Incomplete video")
        for key in CONTROLS:
            if doc["drift"]["w8"][key] != base["drift"]["w8"][models[key][2]]:
                raise ValueError("Video output mismatch")
    else:
        if set(doc["paired"]) != {k + "_minus_" + ref for ref, k in pairs(models)}:
            raise ValueError("Missing paired PCK")
        for name, g in doc["groups"].items():
            if g["points"] != base["groups"][name]["points"] or set(g["scores"]) != set(
                models
            ):
                raise ValueError("Incomplete group")
            for key in CONTROLS:
                if g["scores"][key] != base["groups"][name]["scores"][models[key][2]]:
                    raise ValueError("Different PCK")
            for r in g["scores"].values():
                if (
                    abs(
                        r["PCK10"]
                        - g["scores"][BASE]["PCK10"]
                        - 100 * (r["gained"] - r["lost"]) / g["points"]
                    )
                    > 1e-8
                ):
                    raise ValueError("Unexplained PCK difference")
    return doc


@torch.inference_mode()
def main(splits):
    sums = hashes()
    models = configs()
    ROOT.mkdir(exist_ok=True)
    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples, crowd_samples

    cv2.setNumThreads(1)
    for split in splits:
        if (ROOT / split).exists():
            validate(split, sums, models)
            continue
        nets = {
            name: load(TAG, OUT / pkg, (profile, k, None), profile, True)
            for name, (pkg, profile, k) in models.items()
        }
        print(split, "loaded", len(nets), "packed GPU networks", flush=True)
        with TemporaryDirectory(dir=ROOT) as temp:
            folder = Path(temp) / "transfer"
            folder.mkdir()
            samples = ball_samples() if split == "video" else crowd_samples(split)
            doc, data, pred, ids = infer(nets, samples, folder)
            corroborate(doc, data, split, {k: models[k][2] for k in CONTROLS})
            if split == "video":
                compare_samples(data, models)
                video(doc, data, pred, ids)
            else:
                crowd(doc, data, pred, ids, split)
                paired(doc, data, pred, ids, pairs(models))
            doc.update(
                bundles=sums, policies=models, source=digest(ORIGIN / "transfer.py")
            )
            write(folder / "results.json", doc)
            folder.rename(ROOT / split)
        validate(split, sums, models)
        print(
            "Verified",
            split,
            len(ids),
            sum(q[0] for v in doc["scan_saturations_updates"].values() for q in v),
            flush=True,
        )
        del nets, data, pred, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=tuple(SIZES))
    main(p.parse_args().splits)
