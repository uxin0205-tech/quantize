"""Recompute 06 metrics from verified predictions and form paired factorial contrasts."""

import argparse
import math
import os
from tempfile import NamedTemporaryFile

import numpy as np

from .ablation import INTEGRATED, STUDY, M, Y, validate, verify_package
from .protocol import SYSTEM, TRUTH, VIDEO, read, sha, write
from .system_catalog import save_text
from .system_eval import BASE, HERE, LABELS, boxes_for, scoring
from .system_stats import pack
from .thesis_replay import replay

SEED = 1213
DRAWS = 10000


def person(name):
    evaluate = scoring()[1]
    p = HERE / "detections" / name
    if verify_package(name)["qms"] != read(p / "proof.json")["qms"]:
        raise ValueError("Detector does not match exported model")
    rows = boxes_for(name)
    digest = sha(p / "boxes.json")

    def run(out):
        evaluate.OUT = out
        evaluate.evaluate(rows, BASE, False, 0.25, len(rows), digest)

    replay(
        STUDY / "person",
        name,
        digest,
        sha(LABELS.with_name("instances_val2017.json")),
        run,
    )


def resample(name, weighted, *, cache_dir=None):
    data, counts, point, digest = pack(name, weighted)
    directory = STUDY / "draws" if cache_dir is None else cache_dir
    cache = directory / f"{name}-{digest}-{SEED}-{DRAWS}.npy"

    def one(weights):
        t, f = counts @ weights
        return weighted(data, weights), 200 * t / (weights @ data["gt"] + t + f)

    rng = np.random.default_rng(SEED)

    def sample():
        return np.bincount(rng.integers(0, 5000, 5000), minlength=5000)

    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True)
        result = np.array([one(sample()) for _ in range(DRAWS)])
        with NamedTemporaryFile(dir=cache.parent, delete=False) as f:
            np.save(f, result)
        os.replace(f.name, cache)
    result = np.load(cache, allow_pickle=False)
    if result.shape != (DRAWS, 2) or not np.isfinite(result).all():
        raise ValueError("Invalid paired draws")
    rng = np.random.default_rng(SEED)
    np.testing.assert_allclose(result[0], one(sample()), atol=1e-9, rtol=0)
    return data["image_ids"], data["gt"], np.vstack([point, result]), digest


def stats(diff, primary=False):
    out = {}
    for i, k in enumerate(("AP", "F1")):
        v = diff[:, i]
        out[k] = {
            "difference": float(v[0]),
            "CI95": np.quantile(v[1:], [0.025, 0.975]).tolist(),
        }
        if primary and k == "AP":
            out[k]["CI98.75"] = np.quantile(v[1:], [0.00625, 0.99375]).tolist()
    return out


def contrasts(phase, x):
    if phase == "transfer":
        effects = {}
        for width, a, b in [(3, "parent", "vector"), (4, "mstart", "mvector")]:
            first = x["compact-" + b] - x["compact-" + a]
            second = x["balanced-" + b] - x["balanced-" + a]
            effects[f"{width} 位元 QAT，精簡版 YOLO"] = stats(first)
            effects[f"{width} 位元 QAT，平衡版 YOLO"] = stats(second)
            effects[f"{width} 位元 QAT 增益差，平衡版減精簡版"] = stats(second - first)
        return effects
    j, h, n, t = (x[k] for k in ("J4", "H4", "N4", "T4"))
    other = "L4" if phase == "Y" else "B4"
    return {
        "非均勻碼值主效應": stats(((n - j) + (t - h)) / 2, True),
        "跨組修正主效應": stats(((h - j) + (t - n)) / 2, True),
        "交互作用": stats(t - n - h + j),
        "N4 − J4": stats(n - j),
        "T4 − H4": stats(t - h),
        "H4 − J4": stats(h - j),
        "T4 − N4": stats(t - n),
        "T4 − " + other: stats(t - x[other]),
    }


def motion(folder):
    """Compare joints in crop pixels after verifying identical input boxes."""
    root = HERE / "crops/compact"
    ref = HERE / "scores/compact-w8"
    geom = root / "geometry.npz"
    proof = read(ref / "proof.json")
    if (
        read(root / "proof.json")["geometry"] != sha(geom)
        or sha(root / "proof.json") != proof["inputs"]
        or sha(ref / "outputs.npz") != proof["outputs"]
    ):
        raise ValueError("Changed W8 or crop geometry")
    with (
        np.load(folder / "outputs.npz") as a,
        np.load(ref / "outputs.npz") as b,
        np.load(geom) as g,
    ):
        for k in ("ids", "bbox", "score", "area"):
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], g[k])
        change = a["selected"] != b["selected"]
        dist = np.linalg.norm(
            (a["kp"][..., :2].astype(float) - b["kp"][..., :2])
            * ((192, 256) / g["scale"][:, None, :]),
            axis=-1,
        )
        if (
            dist.shape != (10750, 17)
            or change.shape != dist.shape
            or not np.isfinite(dist).all()
        ):
            raise ValueError("Unexpected joint coordinates")
        return {
            "different_pct": 100 * float(change.mean()),
            "median_px": float(np.median(dist)),
            "p90_px": float(np.quantile(dist, 0.9)),
        }


def compare(phase):
    if phase == "Y":
        ids = {k[1:].upper(): k + "-w6467" for k in Y}
        ids["T4"] = "compact-w6467"
    elif phase == "M":
        ids = {k[1:].upper(): "compact-" + k for k in M}
        ids["T4"] = "compact-table4"
    else:
        ids = {
            f"{y}-{m}": f"{y}-{m}" for y in ("compact", "balanced") for m in INTEGRATED
        }
    points, proofs, inputs, models = {}, {}, {}, {}
    weighted = scoring()[1].weighted_ap
    for label, name in ids.items():
        folder = HERE / "scores" / name
        pf = read(folder / "proof.json")
        y, m = pf["s16"], pf["m04"]
        detector = read(HERE / "detections" / y / "proof.json")
        if (
            pf["inputs"] != sha(HERE / "crops" / y / "proof.json")
            or y + "-" + m != name
            or pf["batch"] != 1
            or pf["joint_group"] != 4
            or detector["with_fp_opcode"] != 0
            or detector["batch"] != 1
            or detector["threshold"] != 0.25
            or detector["source"] != pf["source"]
            or detector["profile"] != y
            or pf["scores"]["boxes"] != read(HERE / "crops" / y / "proof.json")["n"]
        ):
            raise ValueError(name)
        for part, digest in ((y, detector["qms"]), (m, pf["qms"])):
            if (part in Y or part in M) and verify_package(part)["qms"] != digest:
                raise ValueError(part)
            if models.setdefault(part, digest) != digest:
                raise ValueError("Fixed model changed")
        if inputs.setdefault(y, pf["inputs"]) != pf["inputs"]:
            raise ValueError("Changed crop sequence")
        img, gt, obs, digest = resample(name, weighted)
        if not points:
            images, truth = img, gt
        np.testing.assert_array_equal(img, images)
        np.testing.assert_array_equal(gt, truth)
        points[label] = obs
        proofs[label] = {
            "name": name,
            "match": digest,
            "AP": obs[0, 0],
            "F1": obs[0, 1],
            "bytes": pf["bytes"] + detector["bytes"],
            "arms": pf["scores"]["arms"],
            "wrists": pf["scores"]["wrists"],
        }
        if phase == "M":
            proofs[label].update(motion(folder))
        print(name, obs[0], flush=True)
    results = contrasts(phase, points)
    title = {
        "Y": "YOLO 特徵融合區",
        "M": "MambaPose 前三區",
        "transfer": "更換 YOLO 後的倍率訓練增益",
    }[phase]
    lines = [
        "## " + title,
        "",
        "每組 5,000 張，逐圖配對重抽 10,000 次。YOLO 和 MambaPose 各兩個主要 AP 效果另列 98.75% 區間，其他對照供探索。",
        "",
        "| 組別 | Pose AP | F1 | 手腕 PCK | 兩份 QMS MB |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, r in proofs.items():
        lines.append(
            f"| {k} | {r['AP']:.3f} | {r['F1']:.3f} | {r['wrists']:.3f} | {r['bytes'] / 1e6:.3f} |"
        )
    if phase == "M":
        lines += [
            "",
            "固定 10,750 個人框。以下差距以 W8 輸出為參照，單位為 192 × 256 裁切上的像素。",
            "",
            "| 組別 | 選格不同 | 座標差中位數 | 座標差 P90 |",
            "|---|---:|---:|---:|",
        ]
        for k, r in proofs.items():
            lines.append(
                f"| {k} | {r['different_pct']:.3f}% | {r['median_px']:.3f} | {r['p90_px']:.3f} |"
            )
    lines += ["", "| 比較 | AP 差 | 95% 區間 | 98.75% 區間 |", "|---|---:|---:|---:|"]

    def interval(x):
        return f"[{x[0]:+.3f}, {x[1]:+.3f}]" if x else "—"

    for key, e in results.items():
        a = e["AP"]
        lines.append(
            f"| {key} | {a['difference']:+.3f} | {interval(a['CI95'])} | {interval(a.get('CI98.75'))} |"
        )
    save_text(STUDY / (phase + ".md"), "\n".join(lines) + "\n")
    write(
        STUDY / (phase + ".json"),
        {
            "seed": SEED,
            "draws": DRAWS,
            "plan": sha(STUDY / "plan.json"),
            "models": models,
            "inputs": inputs,
            "profiles": proofs,
            "effects": results,
        },
    )


def moving(rows, centers):
    hits, top, miss, lower, ties = 0, 0, [], [], []
    for i, c in enumerate(centers["points"], centers["first_frame"]):
        balls = sorted(rows[i]["balls"], key=lambda r: -r["confidence"])
        if len(balls) > 1 and balls[0]["confidence"] == balls[1]["confidence"]:
            ties.append(i)
        dist = [math.dist(c, v["keypoints"][0][:2]) for v in balls]
        if min(dist, default=math.inf) <= 10:
            hits += 1
            if dist[0] <= 10:
                top += 1
            else:
                lower.append(i)
        else:
            miss.append(i)
    return {"hits": hits, "top1": top, "miss": miss, "lower": lower, "ties": ties}


def video():
    from .person_video import compare as agreement
    from .person_video import matches

    ref = read(TRUTH)
    c = read(SYSTEM / "comparision/video_test/moving_ball/centers.json")
    if sha(VIDEO) != c["source_sha256"] or len(ref) != 294 or len(c["points"]) != 33:
        raise ValueError("Unexpected source video")
    base = moving(ref, c)
    doc = {"reference": sha(TRUTH), "original_moving": base, "models": {}}
    lines = [
        "## 範例影片的 294 幀",
        "",
        "以原版為對照，逐幀配對 IoU ≥ 0.5 的同類框。手腕與球棒端點為原圖像素差中位數，端點沿用原本順序。移動球只用第 97 至 129 幀的目視參考，不能當成正式 AP。",
        "",
        "| 設定 | 人次 | 手腕差 | 球棒端點差 | 找到移動球 | 最高分選對 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 原版 | {sum(len(r['persons']) for r in ref)} | — | — | {base['hits']}/33 | {base['top1']}/33 |",
    ]
    for y in ("balanced", "compact"):
        path = STUDY / (y + "-w6467-video.json")
        rows = read(path)
        if [r["frame_index"] for r in rows] != list(range(294)):
            raise ValueError("Incomplete video")
        stats = agreement(ref, rows)
        diff = {}
        for key in ("persons", "bats"):
            shifts = []
            for a, b in zip(ref, rows, strict=True):
                for i, j, _ in matches(a[key], b[key]):
                    left, right = (
                        np.array(v[key][k]["keypoints"])[:, :2]
                        for v, k in ((a, i), (b, j))
                    )
                    if left.shape != right.shape or len(left) != (
                        17 if key == "persons" else 2
                    ):
                        raise ValueError("Keypoint mismatch")
                    d = np.linalg.norm(left - right, axis=1)
                    shifts.extend(d[9:11] if key == "persons" else d)
            diff[key] = {
                "n": len(shifts),
                "median": float(np.median(shifts)),
                "p90": float(np.quantile(shifts, 0.9)),
            }
        sample = moving(rows, c)
        doc["models"][y] = {
            "video_sha": sha(path),
            "agreement": stats,
            "difference": diff,
            "moving": sample,
        }
        lines.append(
            f"| {y} + w6467 | {stats['persons']['predicted']} | {diff['persons']['median']:.2f} | {diff['bats']['median']:.2f} | {sample['hits']}/33 | {sample['top1']}/33 |"
        )
    save_text(STUDY / "video.md", "\n".join(lines) + "\n")
    write(STUDY / "video.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["compare", "video"])
    p.add_argument("phase", choices=["Y", "M", "transfer", "compare"])
    args = p.parse_args()
    validate()
    if args.action == "video":
        video()
    else:
        compare(args.phase)
