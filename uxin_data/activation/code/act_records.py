"""Verified access to the saved predictions, joint matches, paired AP and coverage."""

from functools import cache

import act_plan as p
import numpy as np
from baseball_eval import target as sport
from final06.system_eval import LABELS
from sweep_det import evidence, target
from sweep_pose import crop_dir, dest
from variants import unique_sites

ORIGINAL = ("input8", "input8")
AP = ("AP", "AP50", "AP75")


@cache
def detector(y):
    f = target(y)
    proof = p.read(f)
    scores = p.read(f.with_name("scores.json"))
    assert scores["inference"] == p.sha(f)
    assert proof["images"] == scores["images"] == 5000
    assert proof["raw"] == p.sha(f.with_name("raw.npz"))
    for k, h in scores["predictions"].items():
        assert h == p.sha(f.with_name(k + ".json"))
    meta = proof["design"]
    assert meta["name"] == y and meta["inputs"] == p.sha(p.IMAGES)
    assert meta["qms"] == p.QMS["s16"]
    assert all(
        meta[k] == a for k, a in evidence(y[:-1], p.CODE / "sweep_det.py").items()
    )
    ext = p.read(sport(y))
    assert ext["design"]["name"] == y and ext["design"]["qms"] == p.QMS["s16"]
    assert all(
        ext["design"][k] == a
        for k, a in evidence(y[:-1], p.CODE / "baseball_eval.py").items()
    )
    row = dict(detector=y, bits=int(y[-1]), images=5000, **scores["metrics"])
    for k, n in (("bbat", 683), ("mlb", 408)):
        data = ext[k]
        assert ext[k + "_outputs"] == p.sha(sport(y).with_name(k + ".bin"))
        assert data["images"] == n
        row[k + "_images"] = n
        for c in ("ball", "bat") if k == "bbat" else ("ball",):
            part = data[c]
            prefix = f"{k}_{c}_"
            for key in AP:
                row[prefix + key] = (
                    100 * data[c + "_ap"]["AP50_95" if key == "AP" else key]
                )
            for key in ("precision", "recall", "f1"):
                row[prefix + key] = 100 * part[key]
            for key in ("tp", "pred", "gt"):
                row[prefix + key] = part[key]
    points = ext["bbat"]["points"]
    row.update(
        bbat_bat_visible=points["visible"],
        bbat_endpoints=100 * points["point10"] / points["visible"],
    )
    for k in ("point02", "point05", "point10", "point15"):
        row["bbat_bat_" + k] = points[k]
    return row


def record(y, m):
    return dest(y, m).parent.parent / "results" / (m + ".json")


def folder(y, m):
    return dest(y, m).parent.parent / "scores" / m


@cache
def pose(y, m):
    raw = dest(y, m)
    proof = p.read(raw)
    meta = proof["design"]
    info = p.read(record(y, m))
    assert proof["raw"] == p.sha(raw.with_suffix(".npz"))
    assert info["pairs"] == p.sha(raw)
    assert (
        info["detector"] == meta["detector"] == y and info["pose"] == meta["pose"] == m
    )
    assert meta["qms"] == p.QMS["m04"] and meta["boxes"] == p.sha(
        crop_dir(y) / "proof.json"
    )
    assert info["result"]["images"] == 5000 and info["result"]["box_threshold"] == 0.25
    assert detector(y)["person_boxes"] == proof["n"] == info["result"]["boxes"]
    assert sum(a[1] for a in proof["scans"]) == 847872 * proof["n"]
    assert not any("float" in dtype for dtype in proof["types"])
    scope = m[:-1]
    if scope in p.SCOPES:
        sig = evidence(scope, p.CODE / "sweep_pose.py")
    else:
        if scope == "compact":
            from compact_steps import plan
        elif scope == "range":
            from range_control import plan
        elif scope.startswith("g") and scope.endswith("a"):
            from channel_groups import plan
        elif scope == "grouped":
            from sweep_groups import plan
        else:
            from sweep_extra import plan

        sig = {
            **evidence("uniform", p.CODE / "sweep_extra.py"),
            **plan(scope),
            "variant": p.sha(p.CODE / "variants.py"),
            "predict": p.sha(p.CODE / "sweep_pose.py"),
        }
    assert all(meta[k] == value for k, value in sig.items())
    root = folder(y, m)
    for key, ext in (
        ("outputs", "outputs.npz"),
        ("joints", "s16-m04-joints.csv"),
        ("images", "s16-m04-images.csv"),
        ("matches", "s16-m04-matches.npz"),
        ("scores", "s16-m04-scores.json"),
    ):
        assert info[key] == p.sha(root / ext)
    assert p.read(root / "s16-m04-scores.json")["result"] == info["result"]
    f = raw.parent.parent / "auxiliary" / info["sample"]
    assert f.name == f"{m}-{info['matches']}-1213-10000.npy" and info["draws"] == p.sha(
        f
    )
    draws = np.load(f)
    assert draws.shape == (10000,) and np.isfinite(draws).all()
    if (y, m) == ORIGINAL:
        assert info["result"] == p.read(p.PRIOR / "results/ptq.json")["result"]
    return info["result"], draws


def points(pair):
    return pose(*pair)[0]


def diff(a, b=ORIGINAL, prefix=""):
    pa, va = pose(*a)
    pb, vb = pose(*b)
    lo, hi = np.percentile(va - vb, [2.5, 97.5])
    return {
        prefix + k: v
        for k, v in zip(
            ("delta", "low_95", "high_95"),
            (pa["AP"] - pb["AP"], float(lo), float(hi)),
            strict=True,
        )
    }


def row(pair):
    y, m = pair
    metrics = points(pair)
    result = dict(
        detector=y,
        pose=m,
        yolo_bits=int(y[-1]),
        pose_bits=int(m[-1]),
        **{
            k: v
            for k, v in metrics.items()
            if k not in ("code", "all", "box_threshold")
        },
        PCK_all=metrics["all"],
        **diff(pair, prefix="original_"),
    )
    result["scan_clips"] = sum(r[0] for r in p.read(dest(y, m))["scans"])
    return result


@cache
def subsets():
    ids = sorted(a["id"] for a in p.read(LABELS)["images"])
    ann = p.read(LABELS.with_name("instances_val2017.json"))
    assert ids == sorted(a["id"] for a in ann["images"]) and len(ids) == 5000
    masks = {}
    for cls, tag, n in ((39, "baseball bat", 97), (37, "sports ball", 169)):
        assert next(a["name"] for a in ann["categories"] if a["id"] == cls) == tag
        selected = {
            a["image_id"] for a in ann["annotations"] if a["category_id"] == cls
        }
        assert len(selected) == n
        masks[tag] = np.isin(ids, sorted(selected))
    return ids, masks


def envelope(tp, fp, gt):
    # COCO's monotone precision envelope evaluated at 101 recall thresholds.
    t = tp.cumsum(1)
    denom = np.maximum(1, t + fp.cumsum(1))
    pr = np.maximum.accumulate((t / denom)[:, ::-1], axis=1)[:, ::-1]
    loc = np.array([np.searchsorted(v, np.linspace(0, 1, 101)) for v in t / gt])
    return 100 * np.take_along_axis(np.pad(pr, ((0, 0), (0, 1))), loc, axis=1)


def joint_info(pair):
    ids, masks = subsets()
    where = folder(*pair)
    r = points(pair)
    data = np.loadtxt(
        where / "s16-m04-images.csv", delimiter=",", skiprows=1, dtype=np.int64
    )
    assert (
        data.shape == (5000, 7)
        and data[:, 5].sum() == 16671
        and data[:, 1].sum() == 6352
    )
    np.testing.assert_array_equal(data[:, 0], ids)
    joints = []
    for line in p.rows(where / "s16-m04-joints.csv"):
        record = {"detector": pair[0], "pose": pair[1], "joint": line["joint"]}
        for k in ("labelled", "matched", "hits"):
            record[k] = int(line[k])
        for k in ("PCK_all", "PCK_matched"):
            record[k] = float(line[k])
        if record["joint"] in ("wrists", "elbows", "arms", "all"):
            assert abs(r[record["joint"]] - record["PCK_all"]) < 1e-7
        joints.append(record)
    assert len(joints) == 21 and joints[-1]["hits"] == int(data[:, 6].sum())
    slices = []
    with np.load(where / "s16-m04-matches.npz") as records:
        np.testing.assert_array_equal(records["image_ids"], ids)
        np.testing.assert_array_equal(records["gt"], data[:, 1])
        tp, fp, groups = records["tp"], records["fp"], records["groups"]
        grid = envelope(tp, fp, 6352)
        ap = grid.mean(1)
        levels = []
        for i, matched in enumerate(tp.sum(1)):
            levels.append(
                {
                    "detector": pair[0],
                    "pose": pair[1],
                    "OKS": (50 + 5 * i) / 100,
                    "AP": float(ap[i]),
                    "matched": int(matched),
                    "GT": 6352,
                    "max_recall": 100 * int(matched) / 6352,
                    "recall_points": int(
                        (np.linspace(0, 1, 101) <= matched / 6352).sum()
                    ),
                    "recall90_contribution": float(grid[i, 90] / 101),
                }
            )
        np.testing.assert_allclose(
            [ap.mean(), ap[0], ap[5]], [r[k] for k in AP], atol=1e-7, rtol=0
        )
        for tag, mask in masks.items():
            gt, _, _, _, count, hits = map(int, data[mask, 1:].sum(0))
            take = mask[groups]
            ap = envelope(tp[:, take], fp[:, take], gt).mean(1)
            slices.append(
                {
                    "detector": pair[0],
                    "pose": pair[1],
                    "subset": tag,
                    "images": int(mask.sum()),
                    "GT": gt,
                    "AP": float(ap.mean()),
                    "AP50": float(ap[0]),
                    "AP75": float(ap[5]),
                    "arms_labelled": count,
                    "arms_hit": hits,
                    "arms": 100 * hits / count,
                }
            )
    return joints, slices, levels


def totals(rows):
    sites = unique_sites(rows)
    n = sum(r["values"] for r in sites)
    nz = sum(r["nonzero"] for r in sites)
    lost = sum(r["to_zero"] for r in sites)
    clipped = sum(r["clipped"] for r in sites)
    qbits = sum(r["values"] * r["bits"] for r in sites)
    sbits = sum((r["values"] // r["group"]) * r["step_bits"] for r in sites)
    return {
        "sites": len(sites),
        "features": sum(r["kind"] == "feature" for r in sites),
        "matrix_sites": sum(r["kind"] == "input" for r in rows),
        "reused": sum(r["site"].endswith(" [stored]") for r in rows),
        "values": n,
        "nonzero": nz,
        "to_zero": lost,
        "zero_pct": 100 * lost / max(1, nz),
        "clipped": clipped,
        "clipped_pct": 100 * clipped / n,
        "code_bpv": qbits / n,
        "step_bpv": sbits / n,
        "ideal_bpv": (qbits + sbits) / n,
    }
