"""Replay OCHuman AP with whole-image resampling and direct annotated-person PCK."""

import argparse
from functools import lru_cache
from itertools import islice

import numpy as np

from final06.protocol import read, sha, write
from final06.system_eval import scoring

from .estimate import DRAWS, ROOT, SEED, SEEDS, interval
from .external import audit, boxes
from .holdout import DATA, DETECTORS, EXP, GT, STUDY, TRIALS, split
from .resampling import draws, sampled, verified

N = 2231
PEOPLE = 3819
BANDS = {"visible": 2, "occluded": 1}
RADIUS = 0.10
OMIT = 1194


@lru_cache(None)
def annotations():
    anns = split()["annotations"]
    ids = np.array([v["image_id"] for v in anns], dtype=np.int64)
    area = np.array([v["area"] for v in anns], dtype=float)
    gt = np.array([v["keypoints"] for v in anns], dtype=float).reshape(-1, 17, 3)
    bounds = np.array([v["bbox"] for v in anns], dtype=float)
    np.testing.assert_allclose(area, bounds[:, 2] * bounds[:, 3], atol=1e-8, rtol=0)
    bounds[:, 2:] += bounds[:, :2]
    if len(ids) != PEOPLE or np.any(area <= 0) or not np.isfinite(gt).all():
        raise ValueError("Unexpected annotated size")
    if not np.array_equal(np.unique(ids), np.arange(1, N + 1)):
        raise ValueError("Unexpected external identity order")
    return ids, bounds, area, gt


def pck_counts(pred):
    ids, bounds, area, gt = annotations()
    np.testing.assert_array_equal(ids, pred["ids"])
    np.testing.assert_array_equal(bounds, pred["bbox"])
    np.testing.assert_array_equal(np.ones_like(ids), pred["score"])
    xy = pred["kp"][..., :2].astype(float)
    if xy.shape != gt[..., :2].shape or not np.isfinite(xy).all():
        raise ValueError("Missing annotated pose")
    err = np.linalg.norm(xy - gt[..., :2], axis=2)
    inside = err <= RADIUS * np.sqrt(area[:, None])
    visibility = audit()["visibility"]
    result = {}
    for band, v in BANDS.items():
        mask = gt[..., 2] == v

        def counts(m):
            return np.bincount(ids - 1, weights=m.sum(1), minlength=N).astype(np.int64)

        hits, den = counts(mask & inside), counts(mask)
        if (
            den.sum() != visibility[str(v)]
            or np.any(hits > den)
            or int(hits.sum()) != int((mask & inside).sum())
        ):
            raise ValueError("Visibility or annotation counting mismatch")
        result[band] = (hits, den)
    return result


def pck_draws(counts):
    keys = list(counts)
    result = {k: {} for k in keys}
    for band in BANDS:
        hits = np.stack([counts[k][band][0] for k in keys])
        den = counts[keys[0]][band][1]
        if not all(np.array_equal(counts[k][band][1], den) for k in keys):
            raise ValueError("Expected a common set of annotated joints")
        numerators = np.vstack([hits, den]).astype(float)
        rng = draws(N)
        accum = [numerators.sum(1)[None, :]]
        while items := list(islice(rng, 200)):
            accum.append(np.stack(items) @ numerators.T)
        all_images = np.concatenate(accum)
        if np.any(all_images[:, -1] == 0) or all_images.shape != (
            DRAWS + 1,
            len(keys) + 1,
        ):
            raise ValueError("Unobservable PCK bootstrap")
        for j, k in enumerate(keys):
            result[k][band] = 100.0 * all_images[:, j] / all_images[:, -1]
    return result


def check(path, digest, score):
    a, s, d = verified(path, digest, DATA, score.weighted_ap)
    ids = annotations()[0]
    np.testing.assert_array_equal(a["image_ids"], np.arange(1, N + 1))
    np.testing.assert_array_equal(a["gt"], np.bincount(ids - 1, minlength=N))
    if (
        s["people"] != PEOPLE
        or s["images"] != N
        or abs(
            score.weighted_ap(a, (a["image_ids"] != OMIT).astype(float)) - s["omit1194"]
        )
        > 1e-7
    ):
        raise ValueError("Unreproducible external sample")
    return a, s, d


@lru_cache(None)
def geometry(det):
    path = EXP / "crops" / det
    f = path / "proof.json"
    rec = read(f)
    gtboxes = boxes(det)
    source = sha(EXP / "detections" / det / "boxes.json")
    if (
        rec["profile"] != det
        or rec["source"] != audit()["system"]
        or rec["n"] != len(gtboxes)
        or rec["boxes"] != source
        or rec["geometry"] != sha(path / "geometry.npz")
        or rec["rgb"] != sha(path / "rgb.npy")
    ):
        raise ValueError("Unverified external crops")
    with np.load(path / "geometry.npz", allow_pickle=False) as geom:
        return sha(f), dict(geom)


def person(det, score):
    a, s, d = check(
        EXP / "person" / det, sha(EXP / "detections" / det / "boxes.json"), score
    )
    if len(a["gt"]) != N:
        raise ValueError("Person and pose images differ")
    return {"det": det, "matches": d, **s}


def replay(det, tag, score, info):
    path = EXP / "scores" / (det + "-" + tag)
    receipt = path / "proof.json"
    p = read(receipt)
    key = info["models"]["m04"][tag]
    crop_id, geom = geometry(det)
    if (
        p["inputs"] != crop_id
        or p["with_fp_opcode"]
        or p["batch"] != 1
        or p["joint_group"] != 4
        or p["source"] != info["system"]
        or (p["s16"], p["m04"]) != (det, tag)
        or p["machine"] != sha(path / "machine.json")
        or any(p[k] != v for k, v in key.items())
        or p["outputs"] != sha(path / "outputs.npz")
    ):
        raise ValueError(("Invalid pose reference", path))
    a, s, d = check(path, p["outputs"], score)
    if p["matches"] != d or p["scores"] != {
        **s,
        "boxes": len(geom["ids"]),
        "box_threshold": 0.25,
    }:
        raise ValueError("Score receipt does not match")
    counts = None
    with np.load(path / "outputs.npz", allow_pickle=False) as pred:
        for k in ("ids", "bbox", "score", "area"):
            np.testing.assert_array_equal(pred[k], geom[k])
        if det == GT:
            counts = pck_counts(pred)
    seed, arm = STUDY.get(tag, (None, tag))
    rec = {
        "det": det,
        "pose": tag,
        "arm": arm,
        "seed": seed,
        "m04_qms": key["qms"],
        "s16_qms": None if det == GT else info["models"]["s16"][det]["qms"],
        "matches": d,
        "proof": sha(receipt),
        "kernels": p["kernels"],
        "inputs": crop_id,
        **p["scores"],
    }
    if counts:
        for b, (hits, den) in counts.items():
            rec[b + "_hits"] = int(hits.sum())
            rec[b + "_n"] = int(den.sum())
            rec[b + "_pck"] = 100 * float(hits.sum()) / float(den.sum())
    return rec, sampled("ochuman-" + det + "-" + tag, a, d, score.weighted_ap), counts


def contrasts(by_seed, primary=False):
    a, b = (np.stack([by_seed[arm, s] for s in SEEDS]) for arm in ("scale", "vector"))
    return {
        "scale": float(a[:, 0].mean()),
        "vector": float(b[:, 0].mean()),
        **interval(a - b, primary=primary),
    }


def analyze(partial=False):
    info = audit()
    if (info["draws"], info["seed"], info["alpha"], info["val_overlap"]) != (
        DRAWS,
        SEED,
        0.05,
        [OMIT],
    ):
        raise ValueError("Wrong external uncertainty protocol")
    score = scoring()[1]
    rows = []
    persons = []
    positions = {}
    samples = {}
    for det, tag in TRIALS:
        if partial and not (EXP / "scores" / (det + "-" + tag) / "proof.json").exists():
            continue
        rec, boot, counts = replay(det, tag, score, info)
        rows.append(rec)
        samples[det, rec["arm"], rec["seed"]] = boot
        if counts is not None:
            positions[rec["arm"], rec["seed"]] = counts
        print(det, tag, rec["AP"], rec.get("occluded_pck", ""), flush=True)
    if partial:
        return rows
    for det in DETECTORS:
        persons.append(person(det, score))
    if len(rows) != 22 or len(positions) != 7:
        raise ValueError("Incomplete external grid")
    effects = {}
    for det in ("compact", "balanced", GT):
        subset = {(a, s): v for (d, a, s), v in samples.items() if d == det}
        effect = contrasts(subset, det == "compact")
        omit = {(v["arm"], v["seed"]): v["omit1194"] for v in rows if v["det"] == det}
        masked = [omit["scale", s] - omit["vector", s] for s in SEEDS]
        effects[det] = {
            **effect,
            "omit1194": float(np.mean(masked)),
            "omit1194_seed_deltas": masked,
        }
    pck = pck_draws(positions)
    for band in BANDS:
        effects[band + "_pck"] = contrasts({k: v[band] for k, v in pck.items()})
    vis, occ = ({k: v[b] for k, v in pck.items()} for b in BANDS)
    effects["occluded_minus_visible"] = contrasts({k: occ[k] - vis[k] for k in occ})
    result = {
        "rows": rows,
        "person": persons,
        "effects": effects,
        "pck_radius": RADIUS,
        "images": N,
        "gt": PEOPLE,
        "draws": DRAWS,
        "draw_seed": SEED,
        "seeds": SEEDS,
        "unit": "image",
        "paired": True,
        "protocol": sha(EXP / "audit.json"),
        "test_annotations": info["test"],
        "source": info["system"],
    }
    write(ROOT / "external.json", result)
    print(effects["compact"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    analyze(p.parse_args().partial)
