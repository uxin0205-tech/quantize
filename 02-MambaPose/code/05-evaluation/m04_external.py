"""Frozen M04 transfer to CrowdPose and the original fixed-box baseball video."""

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from m04_integer import RD, interp
from region_formal import load
from region_layout import ROOT, write

from .data import digest, study
from .dev import BASE
from .m04_data import TAG, prepare
from .m04_examples import examples
from .selection import verify_ledgers

ORIGIN = ROOT.parent / "system/mamba_part/joint_study"
SEED = 1220
DRAWS = 1000


def experiments(lock):
    selected = [row["key"] for row in lock["chosen"].values()]
    old = [d["previous"] for d in lock["comparisons"].values()]
    from .m04_reference import KEYS

    study3 = list(reversed(KEYS.values()))
    return list(
        dict.fromkeys([BASE, *selected, *old, *lock["controls"].values(), *study3])
    )


def capture_gap(net):
    result = []
    affine = net.affine

    def run(name, x):
        y = affine(name, x)
        if name == RD + "selector.2":
            v = y.squeeze(-1)
            mass = v.clamp_min(0) + interp(v, net.lut["mass_softplus"], 4096) + 2
            result.append(mass.topk(2, dim=-1).values.cpu().numpy())
        return y

    net.affine = run
    return result


def infer(nets, source, dest):
    ids = []
    matrices = []
    output = defaultdict(list)
    pixels = []
    h = hashlib.sha256()
    raw_gap = capture_gap(nets[BASE])

    def flush():
        a = np.stack(pixels)
        if a.dtype != np.uint8 or a.shape[1:] != (256, 192, 3):
            raise ValueError("Crop layout")
        h.update(a.tobytes())
        x = torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().cuda()
        for k, net in nets.items():
            pred = net(x)
            if (pred["xy"].dtype, pred["selected"].dtype, pred["score"].dtype) != (
                torch.int16,
                torch.int8,
                torch.int16,
            ):
                raise TypeError("Expected integer outputs")
            for field, val in pred.items():
                output[k + "__" + field].append(val.cpu().numpy())
        pixels.clear()

    for image, matrix, meta in source:
        ids.append(meta)
        matrices.append(matrix)
        pixels.append(image)
        if len(pixels) == 64:
            flush()
        if len(ids) % 4096 == 0:
            print(len(ids), "transfer crops", flush=True)
    if pixels:
        flush()
    data = {k: np.concatenate(v) for k, v in output.items()}
    data["top2"] = np.concatenate(raw_gap)
    data["image_person"] = np.asarray([(r["image"], r["person"]) for r in ids])
    np.savez_compressed(dest / "predictions.npz", **data)
    observed = {k: net.counts.tolist() for k, net in nets.items()}
    if any(sum(q[1] for q in obs) != len(ids) * 847872 for obs in observed.values()):
        raise ValueError("Incomplete transfer passes")
    pred = {}
    for k in nets:
        crop = data[k + "__xy"].astype(np.float32) / 128
        pred[k] = np.stack(
            [cv2.transform(x[None], m)[0] for x, m in zip(crop, matrices, strict=True)]
        )
        if not np.isfinite(pred[k]).all():
            raise ValueError("Invalid coordinates")
    doc = {
        "rgb_sha256": h.hexdigest(),
        "prediction_digest": digest(dest / "predictions.npz"),
        "people": len(ids),
        "examples": examples(data, pred, ids, matrices),
        "scan_saturations_updates": observed,
    }
    return doc, data, pred, ids


def group_bootstrap(hits, mask, index, klist):
    """Resample images in identical order and carry their original labeled denominators."""
    denom = np.bincount(index, weights=mask.sum(1))
    nums = np.stack(
        [np.bincount(index, weights=(hits[k] & mask).sum(1)) for k in klist]
    )
    draws = []
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS // 50):
        ix = rng.integers(len(denom), size=(50, len(denom)))
        draws.append(100 * nums[:, ix].sum(-1) / denom[ix].sum(-1)[None])
    scores = np.concatenate(draws, 1)
    return {
        k: np.percentile(s - scores[0], [2.5, 97.5]).tolist()
        for k, s in zip(klist, scores, strict=True)
    }


def crowd(doc, data, pred, ids, split):
    from pose import DATA

    gt = np.stack([s["gt"] for s in ids])
    valid = gt[..., 2] > 0
    side = np.array([s["side"] for s in ids])[:, None]
    crowded = np.array([s["crowd"] for s in ids])[:, None] >= 0.8
    unique, index = np.unique(data["image_person"][:, 0], return_inverse=True)
    expected = {"val": (2000, 7074, 64061), "test": (8000, 29122, 260523)}
    if (len(unique), len(ids), int(valid.sum())) != expected[split]:
        raise ValueError(("Incorrect transfer membership", split))
    joints = np.arange(12)
    arms = (joints >= 2) & (joints < 6)
    mass = data["top2"][:, 5:, 0].astype(np.int64)
    runner = data["top2"][:, 5:, 1].astype(np.int64)
    close = runner * 10 > mass * 9
    clear = runner * 2 <= mass
    masks = {
        "all": valid,
        "arms": valid & arms,
        "wrists": valid & (joints // 2 == 2),
        "elbows": valid & (joints // 2 == 1),
        "crowded_arms": valid & arms & crowded,
        "close": valid & close,
        "clear": valid & clear,
    }
    distance = {
        k: np.linalg.norm(points[:, 5:17] - gt[..., :2], axis=-1) / side
        for k, points in pred.items()
    }
    hit = {k: d <= 0.1 for k, d in distance.items()}
    doc.update(
        images=len(unique),
        common_joints=12,
        draws=DRAWS,
        seed=SEED,
        annotations=digest(
            Path(DATA).parent / f"crowdpose/annotations/mmpose_crowdpose_{split}.json"
        ),
        groups={},
    )
    for label, mask in masks.items():
        if not mask.any():
            raise ValueError("Empty transfer stratum")
        stats = {}
        intervals = (
            group_bootstrap(hit, mask, index, list(pred))
            if label in ("all", "arms", "crowded_arms", "close", "clear")
            else {}
        )
        for key, d in distance.items():
            diff = hit[key].astype(np.int8) - hit[BASE].astype(np.int8)
            switch = data[key + "__selected"][:, 5:] != data[BASE + "__selected"][:, 5:]
            stats[key] = {
                "PCK10": float(100 * hit[key][mask].mean()),
                "PCK05": float(100 * (d[mask] <= 0.05).mean()),
                "gained": int(((diff > 0) & mask).sum()),
                "lost": int(((diff < 0) & mask).sum()),
                "switch_pct": float(100 * switch[mask].mean()),
                "delta10": float(100 * diff[mask].mean()),
                "interval10": intervals.get(key),
            }
        doc["groups"][label] = {"points": int(mask.sum()), "scores": stats}


def video(doc, data, pred, ids):
    prior = ORIGIN / "results/video.npz"
    alternate = ORIGIN.parent / "m05_study/results/video.npz"
    with (
        np.load(prior, allow_pickle=False) as a,
        np.load(alternate, allow_pickle=False) as b,
    ):
        for v in (a, b):
            if not np.array_equal(data["image_person"], v["frame_person"]):
                raise ValueError("Baseball ordering changed")
        fp = a["mlp_margin"]
        delta = float(np.abs(fp - b["m04-219"]).max())
    frames = len(np.unique(data["image_person"][:, 0]))
    if len(ids) != 1207 or frames != 294 or not np.isfinite(fp).all() or delta > 0.01:
        raise ValueError(("Unexpected video", len(ids), frames, delta))
    doc.update(frames=frames, reference=digest(prior), fp_max_abs_check=delta, drift={})
    for ref, xy, confidence in (
        ("w8", pred[BASE], data[BASE + "__score"].astype(float) / 32768),
        ("original", fp[..., :2], fp[..., 2]),
    ):
        doc["drift"][ref] = {}
        for k, points in pred.items():
            d = np.linalg.norm(xy - points, axis=2)
            arm = d[:, 7:11]
            confident = confidence[:, 7:11] >= 0.5
            i, j = np.unravel_index(arm.argmax(), arm.shape)
            doc["drift"][ref][k] = {
                "mean_px": float(d.mean()),
                "median_px": float(np.median(d)),
                "p95_px": float(np.quantile(d, 0.95)),
                "over10": int((d > 10).sum()),
                "arm_mean_px": float(arm.mean()),
                "arm_p95_px": float(np.quantile(arm, 0.95)),
                "arm_over10": int((arm > 10).sum()),
                "arm_points": arm.size,
                "confident_arm_points": int(confident.sum()),
                "confident_arm_over10": int(((arm > 10) & confident).sum()),
                "wrist_over10": int((arm[:, 2:] > 10).sum()),
                "max_arm": {
                    "frame": ids[i]["image"],
                    "person": ids[i]["person"],
                    "joint": int(j + 7),
                    "pixels": float(arm[i, j]),
                },
            }


@torch.inference_mode()
def main(splits):
    lock = verify_ledgers(TAG)
    root = study(TAG)
    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples, crowd_samples

    cv2.setNumThreads(1)
    cases = experiments(lock)
    print("Transfer models", cases, flush=True)
    for split in splits:
        target = root / ("transfer_" + split)
        if target.exists():
            from region_layout import read

            score = read(target / "results.json")
            if (
                score["prediction_digest"] != digest(target / "predictions.npz")
                or list(score["scan_saturations_updates"]) != cases
            ):
                raise ValueError("Transfer record mismatch")
            continue
        nets = {k: load(TAG, k, root) for k in cases}
        with TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp) / "transfer"
            dest.mkdir()
            stream = ball_samples() if split == "video" else crowd_samples(split)
            doc, data, pred, ids = infer(nets, stream, dest)
            if split == "video":
                video(doc, data, pred, ids)
            else:
                crowd(doc, data, pred, ids, split)
            doc["data_source"] = digest(ORIGIN / "transfer.py")
            doc["models"] = {k: lock["records"][k]["payload_sha256"] for k in cases}
            write(dest / "results.json", doc)
            dest.rename(target)
        print(split, doc["people"], doc["prediction_digest"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", choices=["video", "val", "test"], nargs="+")
    main(p.parse_args().splits)
