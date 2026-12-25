"""Hold transfer conditions fixed for the M04 compressed-input and weight experiments."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from infer import network
from region_formal import load
from region_layout import read, write

from .act_package import NAME as INPUTS
from .act_package import OUT, profiles
from .activation_infer import load_model
from .data import digest, study
from .dev import BASE
from .m04_data import TAG, prepare
from .m04_external import ORIGIN, crowd, group_bootstrap, infer, video
from .mirror_data import decoding
from .mirror_package import NAME as MIRROR
from .mirror_package import variants
from .package import verify_bundle

ROOT = study(TAG) / "secondary"
BASELINES = {
    BASE: BASE,
    "a8": "f5_f4_f4_p7",
    "w3_t": "t3_t3_t3_w8",
    "qa_t": "qa0vb_qa0vs_qa0vt_w8",
}


def controls():
    pairs = {name: "a8" for name in profiles() if name != "a8"}
    for name in ("w3", "w4", "qa"):
        for mode in ("o", "x", "y"):
            pairs["mixed" if name == "qa" and mode == "y" else name + "_" + mode] = (
                name + "_t"
            )
    return pairs


def build():
    nets = {BASE: load(TAG, BASE, study(TAG))}
    for name, code in profiles().items():
        model, meta = load_model(name, OUT / INPUTS)
        if meta["key"] != code or name in nets:
            raise ValueError("Wrong input profile")
        nets[name] = model
    with decoding():
        for name in variants():
            tag, model = network(OUT / MIRROR / "weights" / name)
            if model.unused or tag != TAG or name in nets:
                raise ValueError("Wrong mirrored model")
            nets[name] = model
    return nets


def corroborate(doc, data, split, baselines=BASELINES):
    previous = study(TAG) / ("transfer_" + split)
    ref = read(previous / "results.json")
    if ref["rgb_sha256"] != doc["rgb_sha256"] or ref["prediction_digest"] != digest(
        previous / "predictions.npz"
    ):
        raise ValueError("Different transfer input or corrupted baseline")
    with np.load(previous / "predictions.npz", allow_pickle=False) as samples:
        for field in ("top2", "image_person"):
            if not np.array_equal(samples[field], data[field]):
                raise ValueError(("Changed image order or confidence", field))
        for key, prior in baselines.items():
            for suffix in ("__xy", "__score", "__selected"):
                if not np.array_equal(samples[prior + suffix], data[key + suffix]):
                    raise ValueError(("Different outputs on same input", key, suffix))
    doc["replayed"] = baselines


def paired(doc, data, pred, ids, contrasts=None):
    gt = np.stack([s["gt"] for s in ids])
    valid = gt[..., 2] > 0
    denom = np.array([s["side"] for s in ids])[:, None]
    _, index = np.unique(data["image_person"][:, 0], return_inverse=True)
    success = {
        k: np.linalg.norm(v[:, 5:17] - gt[..., :2], axis=-1) <= 0.1 * denom
        for k, v in pred.items()
    }
    if contrasts is not None:
        return paired_scores(doc, success, valid, index, contrasts)
    tests = [(v, k) for k, v in controls().items()]
    for k in ("balanced", "compact", "small"):
        tests.append((k + "_std", k))
    tests.extend([("std4", "peak4"), ("std6", "peak6")])
    for label in ("w3", "w4", "qa"):
        a = "mixed" if label == "qa" else label + "_y"
        tests.extend([(label + "_o", a), (label + "_x", a)])
    paired_scores(doc, success, valid, index, tests)


def paired_scores(doc, success, valid, index, tests):
    doc["paired"] = {}
    group = {}
    for ref, k in tests:
        group.setdefault(ref, []).append(k)
    for ref, keys in group.items():
        values = group_bootstrap(success, valid, index, [ref, *keys])
        for k in keys:
            diff = success[k].astype(np.int8) - success[ref].astype(np.int8)
            delta = 100 * float(diff[valid].mean())
            expected = doc["groups"]["all"]["scores"]
            if abs(expected[k]["PCK10"] - expected[ref]["PCK10"] - delta) > 1e-8:
                raise ValueError("PCK mismatch")
            doc["paired"][k + "_minus_" + ref] = {
                "candidate": k,
                "control": ref,
                "delta": delta,
                "paired_percentile_95": values[k],
                "lost": int((diff[valid] < 0).sum()),
                "gained": int((diff[valid] > 0).sum()),
            }


def arms(doc, data, pred):
    doc["arm_pairs"] = {}
    for k, ref in controls().items():
        d = np.linalg.norm(pred[k][:, 7:11] - pred[ref][:, 7:11], axis=-1)
        confident = data[ref + "__score"][:, 7:11] >= 16384
        doc["arm_pairs"][k] = {
            "control": ref,
            "points": int(d.size),
            "mean": float(d.mean()),
            "p95": float(np.percentile(d, 95)),
            "over10": int((d > 10).sum()),
            "confident_points": int(confident.sum()),
            "confident_over10": int((d[confident] > 10).sum()),
        }


def validate(split, hashes=None):
    path = ROOT / split
    doc = read(path / "results.json")
    if hashes is None:
        hashes = {name: verify_bundle(name, OUT) for name in (INPUTS, MIRROR)}
    if (
        doc["bundles"] != hashes
        or doc["prediction_digest"] != digest(path / "predictions.npz")
        or doc["replayed"] != BASELINES
        or doc["settings"] != {**profiles(), **variants()}
        or doc["people"] != {"video": 1207, "val": 7074, "test": 29122}[split]
        or doc["rgb_sha256"]
        != read(study(TAG) / ("transfer_" + split) / "results.json")["rgb_sha256"]
    ):
        raise ValueError("Transfer input or payload changed")
    counts = doc["scan_saturations_updates"]
    if set(counts) != {BASE, *doc["settings"]} or any(
        sum(r[1] for r in q) != doc["people"] * 847872 for q in counts.values()
    ):
        raise ValueError("Missing transfer outputs")
    return doc


@torch.inference_mode()
def main(splits):
    hashes = {k: verify_bundle(k, OUT) for k in (INPUTS, MIRROR)}
    ROOT.mkdir(exist_ok=True)
    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples, crowd_samples

    for split in splits:
        if (ROOT / split).exists():
            validate(split, hashes)
            continue
        nets = build()
        print(split, "loaded", len(nets), "integer models", flush=True)
        with TemporaryDirectory(dir=ROOT) as td:
            folder = Path(td) / "records"
            folder.mkdir()
            samples = ball_samples() if split == "video" else crowd_samples(split)
            doc, data, pred, ids = infer(nets, samples, folder)
            corroborate(doc, data, split)
            if split == "video":
                video(doc, data, pred, ids)
                arms(doc, data, pred)
            else:
                crowd(doc, data, pred, ids, split)
                paired(doc, data, pred, ids)
            doc.update(
                bundles=hashes,
                settings={**profiles(), **variants()},
                source=digest(ORIGIN / "transfer.py"),
            )
            write(folder / "results.json", doc)
            folder.rename(ROOT / split)
        validate(split, hashes)
        print(
            "Transfer",
            split,
            doc["people"],
            "saturations",
            sum(r[0] for q in doc["scan_saturations_updates"].values() for r in q),
            flush=True,
        )
        del nets, data, pred, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("video", "val", "test"))
    main(p.parse_args().splits)
