"""Exploratory COCO coverage diagnostic before OKS-NMS. It never changes official AP."""

import argparse
from collections import defaultdict
from functools import lru_cache

import numpy as np

from final06.protocol import read, sha, write
from final06.system_eval import HERE, LABELS, boxes_for, scoring
from research06 import geometry as geo

from . import plan as y
from . import pose_plan as m
from .estimate import M_ARCHIVE, ROOT, SEEDS, Y_ARCHIVE, proof, trials

OKS = 0.75
IOU = 0.5


@lru_cache(None)
def people():
    if sha(LABELS) != read(HERE / "sources.json")["annotations"]:
        raise ValueError("Unknown reference")
    ds = read(LABELS)
    ann = [r for r in ds["annotations"] if not r["iscrowd"] and r["num_keypoints"]]
    if len(ann) != 6352 or len({r["id"] for r in ann}) != len(ann):
        raise ValueError("Incorrect labeled population")
    by_id = defaultdict(dict)
    idx = {}
    for i, row in enumerate(ann):
        uid = row["id"]
        idx[uid] = i
        _, _, w, h = row["bbox"]
        unit = 1.25 * max(w / 192, h / 256)
        by_id[row["image_id"]][uid] = (geo.edges(row["bbox"]), unit, row["area"])
    return ann, idx, by_id


@lru_cache(None)
def pair(det):
    ann, idx, labels = people()
    boxes = boxes_for(det)
    known = geo.match(det, labels)
    selected = np.full(len(ann), -1, dtype=np.int32)
    iou_score = np.zeros(len(ann))
    error = np.zeros(len(ann))
    for j in sorted(range(len(boxes)), key=lambda t: -boxes[t]["score"]):
        row = boxes[j]
        p = geo.edges(row["bbox"])
        k = None
        overlap = IOU
        for uid, (q, unit, area) in labels[row["image_id"]].items():
            i = idx[uid]
            if selected[i] != -1:
                continue
            w, h = np.maximum(np.minimum(p[2:], q[2:]) - np.maximum(p[:2], q[:2]), 0)
            inter = w * h
            total = (p[2:] - p[:2]).prod() + (q[2:] - q[:2]).prod() - inter
            jaccard = inter / total if total else 0
            if jaccard >= overlap:
                overlap, k = jaccard, uid
        if k is not None:
            gt, unit, _ = labels[row["image_id"]][k]
            i = idx[k]
            selected[i] = j
            iou_score[i] = overlap
            error[i] = np.mean(abs(p - gt)) / unit
    mask = selected >= 0
    if len(known) != mask.sum() or len(np.unique(selected[mask])) != len(known):
        raise ValueError("Different set of people")
    np.testing.assert_allclose(
        [error[idx[k]] for k in known], list(known.values()), atol=1e-10, rtol=0
    )
    return selected, iou_score, error


def measure(det, tag):
    from metrics import SIGMAS, COCOeval

    ann, _, _ = people()
    row = proof(det, tag)
    path = HERE / "scores" / row["code"]
    receipt = read(path / "proof.json")
    geo_path = HERE / "crops" / det
    if receipt["outputs"] != sha(path / "outputs.npz") or read(geo_path / "proof.json")[
        "geometry"
    ] != sha(geo_path / "geometry.npz"):
        raise ValueError("Stale keypoints or geometry")
    selected, iou, edge = pair(det)
    visible = selected >= 0
    oks = np.zeros(len(selected))
    direct = COCOeval(None, None, "keypoints", SIGMAS)
    if not direct.use_area:
        raise ValueError("Expected COCO mask area")
    with (
        np.load(path / "outputs.npz", allow_pickle=False) as pred,
        np.load(geo_path / "geometry.npz", allow_pickle=False) as g,
    ):
        for k in ("ids", "score", "bbox", "area"):
            np.testing.assert_array_equal(pred[k], g[k])
        pts = pred["kp"]
        b = boxes_for(det)
        np.testing.assert_array_equal(g["ids"], [r["image_id"] for r in b])
        np.testing.assert_allclose(
            g["bbox"], [geo.edges(r["bbox"]) for r in b], atol=2e-4, rtol=1e-6
        )
        np.testing.assert_allclose(
            g["score"], [r["score"] for r in b], atol=1e-6, rtol=0
        )
        for i in np.flatnonzero(visible):
            loc = selected[i]
            direct._gts[0, 1] = [ann[i]]
            direct._dts[0, 1] = [
                {
                    direct.score_key: 1.0,
                    "keypoints": pts[loc].astype(float).reshape(-1).tolist(),
                }
            ]
            oks[i] = direct.computeOks(0, 1)[0, 0]
    if not np.all(np.isfinite(oks) & (oks >= 0) & (oks <= 1)):
        raise ValueError("Unexpected OKS")
    hit = visible & (oks >= OKS)
    stat = {
        "code": row["code"],
        "AP": row["AP"],
        "matched": int(visible.sum()),
        "hit": int(hit.sum()),
        "n": len(ann),
        "recall50": 100 * float(visible.mean()),
        "reached75": 100 * float(hit.mean()),
        "mean_oks_on_matched": float(oks[visible].mean()),
        "bbox_sha": row["detections_sha"],
        "predictions_sha": receipt["outputs"],
        "after_nms": row["after_nms"],
    }
    return stat, (visible, hit, oks, iou, edge)


def compare(after, before):
    """Partition changes over all labels and over common, gained or lost matches."""
    a, h, oks, q, e = after
    b, g, prev, r, f = before
    common = a & b
    add = a & ~b
    lost = b & ~a

    def count(x):
        return int(x.sum())

    gain = count(add & h)
    loss = count(lost & g)
    up = count(common & h & ~g)
    down = count(common & g & ~h)
    total = count(h) - count(g)
    if total != gain - loss + up - down or count(common) + count(add) != count(a):
        raise ValueError("Nonadditive diagnostic")
    return {
        "both": count(common),
        "new_matches": count(add),
        "lost_matches": count(lost),
        "hit_new": gain,
        "hit_lost": loss,
        "improved_on_common": up,
        "worsened_on_common": down,
        "net_new": gain - loss,
        "net_common": up - down,
        "net_hits": total,
        "net_per_100": 100 * total / len(a),
        "common_mean_oks_delta": float((oks - prev)[common].mean()),
        "common_mean_iou_delta": float((q - r)[common].mean()),
        "common_edge_delta": float((e - f)[common].mean()),
    }


def comparisons(area):
    if area == "yolo":
        return [(a, b) for b in ("ynlsq4", "compact") for a in y.ARMS] + [
            tuple(p) for p in read(y.OUT / "protocol.json")["contrasts"]
        ]
    return [(a, m.BASELINE[a[0]]) for a in m.ARMS] + list(m.PRIMARY)


def analyze(area, partial):
    scoring()
    results = []
    data = {}
    parents = Y_ARCHIVE if area == "yolo" else M_ARCHIVE
    for arm, s, det, tag in trials(area):
        path = HERE / "scores" / (det + "-" + tag) / "proof.json"
        if partial and not path.is_file():
            continue
        row, data[arm, s] = measure(det, tag)
        results.append({"arm": arm, "seed": s, **row})
        print(row["code"], row["matched"], row["hit"], flush=True)
    pairs = []
    for a, b in comparisons(area):
        for s in SEEDS:
            ref = b, None if b in parents else s
            if partial and not ((a, s) in data and ref in data):
                continue
            d = compare(data[a, s], data[ref])
            if area == "mamba" and any(
                d[k]
                for k in ("new_matches", "lost_matches", "net_new", "common_edge_delta")
            ):
                raise ValueError("Fixed detector mismatch")
            if partial:
                print(s, a, b, d["net_new"], d["net_common"], d["net_hits"])
            pairs.append({"treatment": a, "baseline": b, "seed": s, **d})
    output = {
        "area": area,
        "type": "exploratory, designed after first S16 scale-only Pose AP",
        "gt": 6352,
        "images": 5000,
        "person_threshold": 0.25,
        "bbox_iou": IOU,
        "hit_oks": OKS,
        "oks_nms": False,
        "rows": results,
        "comparisons": pairs,
        "labels": sha(LABELS),
    }
    if not partial:
        write(ROOT / ("coverage-" + area + ".json"), output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area", choices=("yolo", "mamba"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    analyze(args.area, args.partial)
