"""Paired whole-image bootstrap for group-06 COCO AP. No averaging of predictions."""

import argparse

import numpy as np

from final06.ablation_analysis import DRAWS, SEED, resample
from final06.protocol import RUN, read, sha, write
from final06.system_eval import BASE, HERE, LABELS, scoring

from . import plan as y
from . import pose_plan as m
from .control import OUT
from .plan import SEEDS

Y_ARCHIVE = ("ynw4", "ynlsq4", "ynsd4", "ynlssd4", "ynf4", "compact", "balanced", "w8")
M_ARCHIVE = (
    "uniform4",
    "lsq4",
    "msd4",
    "mlssd4",
    "table4",
    "feature4",
    "mscan",
    "mscanls",
    "mstart",
    "mvector",
    "w6467",
    "w8",
)
ROOT = OUT / "estimates"


def cache_dir(code):
    p = read(HERE / "scores" / code / "proof.json")
    fname = f"{code}-{p['matches']}-{SEED}-{DRAWS}.npy"
    for d in (
        y.YOLO / "draws",
        RUN / "thesis/review/deployment-path/draws",
        RUN / "thesis/ablation/draws",
        RUN / "thesis/review/03-crop/draws",
        RUN / "thesis/coordinates/draws",
    ):
        if (d / fname).is_file():
            return d
    ROOT.mkdir(exist_ok=True, parents=True)
    return ROOT / "draws"


def interval(per_seed, alpha=0.05, primary=False):
    a = np.asarray(per_seed)
    if a.shape != (len(SEEDS), DRAWS + 1) or not np.isfinite(a).all():
        raise ValueError("Incomplete paired resampling")
    center = a.mean(0)
    return {
        "difference": float(center[0]),
        "seeds": a[:, 0].tolist(),
        "leave_one_out": ((a[:, 0].sum() - a[:, 0]) / (len(SEEDS) - 1)).tolist(),
        "confidence": round(100 * (1 - alpha), 5),
        "ci": np.quantile(center[1:], [alpha / 2, 1 - alpha / 2]).tolist(),
        "ci95": np.quantile(center[1:], [0.025, 0.975]).tolist(),
        "primary": primary,
    }


def human(det, score):
    path = (RUN / "thesis" if det in Y_ARCHIVE else y.YOLO) / "person" / det
    info = read(path / (BASE + "-scores.json"))
    match = path / (BASE + "-matches.npz")
    boxes = read(HERE / "detections" / det / "proof.json")
    result = info["result"]
    if (
        info["source_sha"] != boxes["boxes_sha256"]
        or info["annotations_sha"] != sha(LABELS.with_name("instances_val2017.json"))
        or result["images"] != 5000
        or result["boxes"] != boxes["boxes"]
        or info["matches_sha"] != sha(match)
    ):
        raise ValueError("Invalid human detection receipt")
    with np.load(match, allow_pickle=False) as f:
        if (
            len(f["image_ids"]) != 5000
            or abs(score.weighted_ap(dict(f)) - result["AP"]) > 1e-7
        ):
            raise ValueError("Person box AP replay failed")
    return {
        "person_" + k: result[k]
        for k in (
            "AP",
            "AP50",
            "AP75",
            "AP_S",
            "AP_M",
            "AP_L",
            "AR",
            "F1",
            "TP",
            "FP",
            "FN",
        )
    }


def proof(det, label):
    code = f"{det}-{label}"
    path = HERE / "scores" / code
    box = HERE / "detections" / det
    det_p = read(box / "proof.json")
    p = read(path / "proof.json")
    score = p["scores"]
    if (
        p["s16"] != det
        or p["m04"] != label
        or p["batch"] != 1
        or p["joint_group"] != 4
        or p["inputs"] != sha(HERE / "crops" / det / "proof.json")
        or p["machine"] != sha(path / "machine.json")
        or det_p["source"] != sha(HERE / "sources.json")
        or det_p["with_fp_opcode"]
        or det_p["profile"] != det
        or det_p["images"] != 5000
        or det_p["boxes"] != score["boxes"]
        or det_p["threshold"] != 0.25
        or det_p["batch"] != 1
        or len(det_p["shapes"]) != 28
        or det_p["boxes_sha256"] != sha(box / "boxes.json")
        or read(HERE / "crops" / det / "proof.json")["boxes"] != det_p["boxes_sha256"]
    ):
        raise ValueError(("Mismatched system for", code))
    if det.startswith("n27"):
        b = read(y.YOLO / "models" / det / "model.json")
        if b["qms"] != det_p["qms"] or b["manifest"] != det_p["manifest"]:
            raise ValueError("Changed S16")
    if label.startswith("p27"):
        b = read(m.POSE / "models" / label / "model.json")
        if b["qms"] != p["qms"] or b["manifest"] != p["manifest"]:
            raise ValueError("Changed M04")
    return {
        "code": code,
        "det": det,
        "pose": label,
        "s16_bytes": det_p["bytes"],
        "m04_bytes": p["bytes"],
        "total_bytes": det_p["bytes"] + p["bytes"],
        "det_sha": det_p["qms"],
        "pose_sha": p["qms"],
        "scores_sha": sha(path / "proof.json"),
        "shapes": len(det_p["shapes"]),
        "detections_sha": sha(box / "proof.json"),
        "kernels_person": det_p["kernels"],
        "kernels_pose": p["kernels"],
        "matches": p["matches"],
        **{
            k: score[k]
            for k in (
                "boxes",
                "after_nms",
                "AP",
                "AP50",
                "AP75",
                "AP_M",
                "AP_L",
                "AR",
                "F1",
                "elbows",
                "wrists",
            )
        },
    }


def trials(area):
    if area == "yolo":
        return [
            *((a, None, a, "w6467") for a in Y_ARCHIVE),
            *((a, s, y.name(a, s), "w6467") for s in SEEDS for a in y.ARMS),
        ]
    if area == "mamba":
        return [
            *((a, None, "compact", a) for a in M_ARCHIVE),
            *((a, s, "compact", m.name(a, s)) for s in SEEDS for a in m.ARMS),
        ]
    raise ValueError(area)


def analyze(area, partial=False, only_parent=False):
    if (DRAWS, SEED) != (10000, 1213):
        raise ValueError("Bootstrap protocol changed")
    score = scoring()[1]
    keys = trials(area)
    all_rows = []
    draws = {}
    shared = None
    for arm, s, det, label in keys:
        code = f"{det}-{label}"
        if (only_parent and s is not None) or (
            partial and not (HERE / "scores" / code / "proof.json").is_file()
        ):
            continue
        entry = proof(det, label)
        if area == "yolo":
            entry.update(human(det, score))
        ids, truth, array, digest = resample(
            code, score.weighted_ap, cache_dir=cache_dir(code)
        )
        if shared is None:
            shared = ids, truth
        if not (
            np.array_equal(ids, shared[0])
            and np.array_equal(truth, shared[1])
            and digest == entry["matches"]
            and abs(array[0, 0] - entry["AP"]) < 1e-7
        ):
            raise ValueError("Mismatched pairing")
        all_rows.append({"arm": arm, "seed": s, **entry})
        draws[arm, s] = array[:, 0]
        print(code, entry["AP"], flush=True)
    if partial or only_parent:
        return all_rows
    if len(all_rows) != len(keys):
        raise ValueError("Missing scores")
    if area == "yolo":
        ref = "ynlsq4"
        main = read(OUT / "protocol.json")
        alpha = main["alpha_per_contrast"]
        pairs = main["contrasts"]
        extra = [(a, ref) for a in y.ARMS] + [(a, "compact") for a in y.ARMS]
    else:
        main = read(m.POSE / "protocol.json")
        alpha = main["alpha"]
        pairs = main["primary"]
        extra = [(a, m.BASELINE[a[0]]) for a in m.ARMS] + [
            ("db", "uj"),
            ("dm", "uj"),
            ("db", "mvector"),
            ("dm", "mvector"),
        ]

    def values(a):
        if (a, None) in draws:
            return np.broadcast_to(draws[a, None], (len(SEEDS), DRAWS + 1))
        return np.stack([draws[a, s] for s in SEEDS])

    effects = {
        a + "-" + b: interval(values(a) - values(b), alpha, True) for a, b in pairs
    }
    effects.update({a + "-" + b: interval(values(a) - values(b)) for a, b in extra})
    if area == "mamba":
        base, scan, tr, both = map(values, ("dm", "ds", "dt", "db"))
        effects.update(
            {
                "SS2D": interval((scan - base + both - tr) * 0.5),
                "Transformer": interval((tr - base + both - scan) * 0.5),
                "interaction": interval(both - scan - tr + base),
            }
        )
    result = {
        "rows": all_rows,
        "effects": effects,
        "source": sha(HERE / "sources.json"),
        "seeds": SEEDS,
        "draws": DRAWS,
        "bootstrap_seed": SEED,
        "unit": "image",
        "paired": True,
        "n_images": 5000,
        "gt": 6352,
    }
    write(ROOT / (area + ".json"), result)
    return all_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("area", choices=["yolo", "mamba"])
    p.add_argument("--partial", action="store_true")
    p.add_argument("--only-parent", action="store_true")
    args = p.parse_args()
    analyze(args.area, args.partial, args.only_parent)
