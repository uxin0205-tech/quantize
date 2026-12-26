"""Verify cross-dataset performance with the released paired and boundary kernels."""

import argparse
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from region_layout import read, write

from .data import digest, study
from .dev import BASE
from .m04_data import TAG, prepare
from .m04_external import ORIGIN, crowd, infer, video
from .m04_secondary import corroborate, paired
from .narrow_package import NAME as NARROW
from .narrow_package import load as feature_load
from .narrow_package import profiles
from .narrow_paired import pairs as feature_pairs
from .narrow_study import ORIGINAL, verify
from .narrow_study import ROOT as NR
from .package import verify_bundle
from .resident_build import OUT
from .resident_measure import load
from .twin_data import CONTROLS, labels
from .twin_data import ROOT as TW
from .twin_package import NAME as TWIN
from .twin_paired import pairs as table_pairs
from .two_data import ROOT as OLD
from .two_data import labels as prior
from .two_package import NAME as TWO

ROOT = study(TAG) / "extension"
STD = "m04-resident"
BASES = {BASE: BASE, ORIGINAL: "f5_f4_f4_p7"}
DATA = {TWIN: TW, NARROW: NR, TWO: OLD, STD: study(TAG) / "resident"}


def cases(plan):
    previous = {k: n for n, k in prior().items()}
    settings = {name: (NARROW, name, k) for name, k in profiles(plan).items()}
    if settings[ORIGINAL][2] != ORIGINAL:
        raise ValueError("Expected feature reference")
    settings[BASE] = (STD, "w8", BASE)
    for name, k in CONTROLS.items():
        if k != BASE:
            settings[name] = (TWO, previous[k], k)
    settings.update({n: (TWIN, n, k) for n, k in labels().items()})
    if len(settings) != 28 or len({v[2] for v in settings.values()}) != 28:
        raise ValueError("Duplicated policy or invalid profile count")
    return settings


def contrasts(plan, models):
    lookup = {v[2]: name for name, v in models.items()}
    return [
        (lookup[b], lookup[a])
        for a, b in dict.fromkeys([*feature_pairs(plan), *table_pairs().values()])
    ]


def hashes():
    return {k: verify_bundle(k, OUT) for k in DATA}


def build(settings):
    nets = {BASE: load(TAG, OUT / STD, ("w8", BASE, None), BASE, True)}
    for name, (pkg, profile, key) in settings.items():
        if name == BASE:
            continue
        if pkg == NARROW:
            nets[name], info = feature_load(OUT / pkg, profile)
            if info["key"] != key:
                raise ValueError("Unexpected feature profile")
        else:
            nets[name] = load(TAG, OUT / pkg, (profile, key, None), profile, True)
    return nets


def check_real(data, models, *, studies=DATA):
    loc = read(study(TAG) / "secondary/cli.json")["locations"]
    for pkg, directory in studies.items():
        report = read(directory / "verified.json")
        manifest = report["manifest" if pkg == NARROW else "package"]
        if manifest != digest(OUT / pkg / "SHA256SUMS"):
            raise ValueError("Different release from verification")
        for name, (p, label, _) in models.items():
            if p != pkg:
                continue
            expected = report["cases"][label]["real"]
            if p != NARROW:
                expected = expected["outputs"]
            found = {
                f: hashlib.sha256(data[name + "__" + f][loc].tobytes()).hexdigest()
                for f in ("xy", "selected", "score")
            }
            if expected != found:
                raise ValueError(("Different real outputs", name))


def validate(split, sums, models, tests, *, root=ROOT, bases=BASES):
    folder = root / split
    d = read(folder / "results.json")
    ref = read(study(TAG) / ("transfer_" + split) / "results.json")
    if (
        d["people"] != ref["people"]
        or d["bundles"] != sums
        or d["policies"] != {k: list(v) for k, v in models.items()}
        or d["rgb_sha256"] != ref["rgb_sha256"]
        or d["prediction_digest"] != digest(folder / "predictions.npz")
        or d["replayed"] != bases
        or d["source"] != digest(ORIGIN / "transfer.py")
    ):
        raise ValueError("Different release, membership or transfer inputs")
    scans = d["scan_saturations_updates"]
    if set(scans) != set(models) or any(
        sum(c[1] for c in s) != 847872 * d["people"] for s in scans.values()
    ):
        raise ValueError("Incomplete scan coverage")
    if split == "video":
        if d["frames"] != 294 or set(d["drift"]["w8"]) != set(models):
            raise ValueError("Changed video")
        for name, k in bases.items():
            if d["drift"]["w8"][name] != ref["drift"]["w8"][k]:
                raise ValueError("Different repeated video output")
    else:
        if any(
            d[v] != ref[v] for v in ("annotations", "seed", "draws", "images")
        ) or set(d["paired"]) != {a + "_minus_" + b for b, a in tests}:
            raise ValueError("CrowdPose protocol changed")
        for name, v in d["groups"].items():
            ref_group = ref["groups"][name]
            if v["points"] != ref_group["points"] or set(v["scores"]) != set(models):
                raise ValueError("Different transfer visibility or model count")
            if any(v["scores"][n] != ref_group["scores"][k] for n, k in bases.items()):
                raise ValueError("Different reference scores")
        scores = d["groups"]["all"]
        for name, r in d["paired"].items():
            correct = (
                scores["scores"][r["candidate"]]["PCK10"]
                - scores["scores"][r["control"]]["PCK10"]
            )
            if (
                abs(correct - r["delta"]) > 1e-8
                or abs(100 * (r["gained"] - r["lost"]) / scores["points"] - correct)
                > 1e-8
            ):
                raise ValueError(("Different paired PCK count", name))
    return d


def main(splits):
    plan = verify()
    models = cases(plan)
    tests = contrasts(plan, models)
    run(splits, models, tests, hashes())


@torch.inference_mode()
def run(splits, models, tests, sums, *, root=ROOT, bases=BASES, studies=DATA):
    root.mkdir(exist_ok=True)
    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples, crowd_samples

    cv2.setNumThreads(1)
    for split in splits:
        if (root / split).exists():
            validate(split, sums, models, tests, root=root, bases=bases)
            continue
        nets = build(models)
        print("Loaded", split, len(nets), flush=True)
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "transfer"
            folder.mkdir()
            samples = ball_samples() if split == "video" else crowd_samples(split)
            doc, data, pred, ids = infer(nets, samples, folder)
            corroborate(doc, data, split, bases)
            if split == "video":
                check_real(data, models, studies=studies)
                video(doc, data, pred, ids)
            else:
                crowd(doc, data, pred, ids, split)
                paired(doc, data, pred, ids, tests)
            doc.update(
                bundles=sums, policies=models, source=digest(ORIGIN / "transfer.py")
            )
            write(folder / "results.json", doc)
            folder.rename(root / split)
        validate(split, sums, models, tests, root=root, bases=bases)
        print(
            "Verified",
            split,
            len(ids),
            sum(v[0] for x in doc["scan_saturations_updates"].values() for v in x),
            flush=True,
        )
        del nets, data, pred, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("video", "val", "test"))
    main(p.parse_args().splits)
