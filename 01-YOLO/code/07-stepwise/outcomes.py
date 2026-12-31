"""Audit deployment evidence and compare paired B1 Joint4 scores on identical images."""

import argparse
from collections import Counter

import numpy as np
from final06.ablation_analysis import DRAWS, SEED, resample
from final06.protocol import RUN, read, sha, write
from final06.system_eval import BASE, HERE, LABELS, boxes_for, scoring
from study27.estimate import cache_dir

from .design import COLUMNS, OUT, replace
from .validate import (
    EMPTY_POSE,
    EVIDENCE,
    PLAN,
    POSE,
    design,
    det_path,
    link,
    model,
    pose_identity,
    score_path,
)

CAL = RUN / "study27/calibration"
ANCHORS = ("w8", "balanced", "compact", "r27b", "r27c")


def reference(tag):
    if tag.startswith("r27"):
        info = read(CAL / "models" / tag / "model.json")
        meta = info["reduction"]
        key = info["key"]
        ball = CAL / "baseball" / (tag + ".json")
        people = RUN / "study27/neck/person" / tag
    else:
        meta = read(RUN / "s16/reduction.json")["models"][tag]
        key = meta["key"]
        ball = {
            "w8": RUN / "s16/formal/w8_w8_w8_w8.json",
            "balanced": CAL / "baseball/balanced.json",
            "compact": RUN / "thesis/extension/baseball/compact.json",
        }[tag]
        people = RUN / "thesis/person" / tag
    return meta, key, ball, people


def receipt(tag, sizes=None):
    d = read(det_path(tag))
    if (
        d["batch"] != 1
        or d["threshold"] != 0.25
        or d["boxes"] != len(boxes_for(tag))
        or len(d["shapes"]) != 28
        or d["source"] != sha(HERE / "sources.json")
        or d["with_fp_opcode"]
    ):
        raise ValueError(("Not the required B1 detector", tag))
    for k, sig in d["shapes"].items():
        if sha(det_path(tag).parent / "shapes" / (k + ".json")) != sig:
            raise ValueError("Corrupt GPU shape evidence")
    saved = tag in ANCHORS
    if saved:
        meta, key, ball, people = reference(tag)
        parent = tag
        mode = "original"
    else:
        folder, info = model(tag)
        result = read(EVIDENCE / (tag + ".json"))
        meta = info["reduction"]
        key = result["key"]
        mode = design()["activation"].get(tag, "original")
        ball = OUT / "baseball" / (tag + ".json")
        people = OUT / "person" / tag
        parent = link(tag)
        if (
            result["sports"] != sha(ball)
            or result["detections"] != sha(det_path(tag))
            or result["model"] != sha(folder / "model.json")
            or result["qms"] != d["qms"]
            or result["plan"] != sha(PLAN)
            or parent != result["pose_source"]
            or result["poses"] != (sha(score_path(parent)) if parent else None)
            or info["manifest"] != d["manifest"]
            or d["qms"] != info["qms"]
            or d["bytes"] != info["bytes"]
        ):
            raise ValueError(("Detached evidence", tag))
        if (
            sizes
            and key in sizes
            and (sizes[key]["qms"] != d["qms"] or sizes[key]["bytes"] != d["bytes"])
        ):
            raise ValueError("Different file from development compression")
    b = read(ball)
    if (
        b.get("qms", d["qms"]) != d["qms"]
        or b["bbat"]["images"] != 683
        or b["mlb"]["images"] != 408
        or b["single_class_sha256"] != meta["sha256"]
    ):
        raise ValueError("Sports scores do not belong to the same deployment")
    if parent:
        p = pose_identity(parent, d["boxes_sha256"])
        s = p["scores"]
        person = read(people / (BASE + "-scores.json"))
        if (
            person["source_sha"] != d["boxes_sha256"]
            or person["result"]["boxes"] != s["boxes"]
            or person["annotations_sha"]
            != sha(LABELS.with_name("instances_val2017.json"))
            or person["matches_sha"] != sha(people / (BASE + "-matches.npz"))
            or person["result"]["images"] != 5000
        ):
            raise ValueError(("Person score mismatch", tag))
        ap = person["result"]["AP"]
        matches = p["matches"]
    else:
        if d["boxes"] != 0:
            raise ValueError("Missing pose scores")
        s = dict(EMPTY_POSE)
        ap = 0.0
        matches = None
    if not saved and (result["scores"] != s or abs(result["person_ap"] - ap) > 1e-7):
        raise ValueError("Different AP")
    x = b["bbat"]
    mlb = b["mlb"]
    points = x["points"]
    return {
        "tag": tag,
        "key": key,
        "mode": mode,
        "archived": saved,
        "person_AP": ap,
        "pose_AP": s["AP"],
        "pose_F1": s["F1"],
        "boxes": s["boxes"],
        "pose_source": parent,
        "ball_AP": 100 * x["ball_ap"]["AP50_95"],
        "bat_AP": 100 * x["bat_ap"]["AP50_95"],
        "ball_F1": 100 * x["ball"]["f1"],
        "bat_F1": 100 * x["bat"]["f1"],
        "endpoints": 100 * points["point10"] / points["visible"],
        "mlb_F1": 100 * mlb["ball"]["f1"],
        "mlb_AP": 100 * mlb["ball_ap"]["AP50_95"],
        "raw": meta["model_bytes"],
        "bytes": d["bytes"],
        "qms": d["qms"],
        "payload": meta["sha256"],
        "box_hash": d["boxes_sha256"],
        "matches": matches,
        "bbat_hash": b.get("bbat_outputs"),
        "mlb_hash": b.get("mlb_outputs"),
    }


def sample(rows):
    if (DRAWS, SEED) != (10000, 1213):
        raise ValueError("Expected paired bootstrap with fixed seed")
    result = {}
    first = None
    _, score, _ = scoring()
    for tag, row in rows.items():
        parent = row["pose_source"]
        if not parent:
            result[tag] = np.zeros(DRAWS + 1)
        elif parent in result:
            result[tag] = result[parent]
        else:
            code = parent + "-" + POSE
            dest = cache_dir(code) if parent in ANCHORS else OUT / "draws"
            ids, gts, arr, digest = resample(code, score.weighted_ap, cache_dir=dest)
            if first is None:
                first = ids, gts
            if (
                not np.array_equal(ids, first[0])
                or not np.array_equal(gts, first[1])
                or digest != row["matches"]
            ):
                raise ValueError("Image pairing")
            result[tag] = arr[:, 0]
        if abs(result[tag][0] - row["pose_AP"]) > 1e-7:
            raise ValueError("AP replay")
        print(tag, round(row["pose_AP"], 4), row["bytes"], flush=True)
    return result


def comparisons(plan):
    items = list(plan["comparisons"])
    current = next(
        c["tag"] for c in items if c["kind"] == "compact" and c["region"] == 4
    )
    for tag in dict.fromkeys(plan["budget"].values()):
        items.append(
            dict(
                name=tag + "_vs_compact",
                tag=tag,
                reference=current,
                kind="budget_compact",
                region=0,
            )
        )
    for track, refs in (
        ("free", ("w8", "balanced", "compact")),
        ("balanced", ("w8", "balanced", "r27b")),
        ("compact", ("w8", "compact", "r27c")),
    ):
        tag = next(c["tag"] for c in items if c["kind"] == track and c["region"] == 4)
        items.extend(
            {
                "name": track + "_" + ref,
                "tag": tag,
                "reference": ref,
                "kind": "anchor_" + track,
                "region": 0,
            }
            for ref in refs
        )
    items.append(
        {
            "name": "sign_effect",
            "tag": "seqas",
            "reference": "seqaf",
            "kind": "activation_sign_effect",
            "region": 0,
        }
    )
    return items


def family(c):
    k = c["kind"]
    if k in ("replace_t", "insert_t"):
        return "one_t"
    if k.startswith("all_t_"):
        return "all_t"
    if k.startswith("activation_"):
        return "activation"
    return k


def paired(plan, rows, draws):
    pairs = comparisons(plan)
    counts = Counter(map(family, pairs))
    for c in pairs:
        a, b = c["tag"], c["reference"]
        delta = draws[a] - draws[b]
        lo = 0.025 / counts[family(c)]
        q = np.quantile(delta[1:], [0.025, 0.975, lo, 1 - lo])
        c.update(
            delta=float(delta[0]),
            low=float(q[0]),
            high=float(q[1]),
            adjusted_low=float(q[2]),
            adjusted_high=float(q[3]),
            family=family(c),
            n=counts[family(c)],
            bytes=rows[a]["bytes"] - rows[b]["bytes"],
        )
        ra, rb = rows[a], rows[b]
        if c["region"] == 4 and ra["box_hash"] != rb["box_hash"]:
            raise ValueError(("Sports-only change moved a box", a, b))
        if c["region"] == 3 and any(ra[k] != rb[k] for k in ("bbat_hash", "mlb_hash")):
            raise ValueError(("Person-only change moved the other branch", a, b))
        if c["kind"].startswith("activation") and ra["qms"] != rb["qms"]:
            raise ValueError("Changed weights in activation test")
        if c["kind"] == "activation_routes" and any(
            ra[k] != rb[k] for k in ("bbat_hash", "mlb_hash", "box_hash")
        ):
            raise ValueError("Lossless input staging claim invalid")
    return pairs


def interactions(plan, rows, draws):
    """Does compensation help more with four levels than with three?"""
    parent = plan["models"][plan["activation_parent"]]
    names = {
        key: tag for tag, key in plan["models"].items() if tag not in plan["activation"]
    }
    results = []
    for i in range(4):
        tags = [names[replace(parent, i, m)] for m in ("aware", "trif", "quad", "t2")]
        if any(rows[tag]["mode"] != "original" for tag in tags):
            raise ValueError("Activation mode changed in the 2-bit comparison")

        def contrast(values):
            a, b, c, d = (values[tag] for tag in tags)
            return (d - c) - (b - a)

        delta = contrast(draws)
        low, high, adjusted_low, adjusted_high = np.quantile(
            delta[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4]
        )
        metrics = {
            k: contrast({tag: rows[tag][k] for tag in tags})
            for k in (*COLUMNS, "pose_AP")
        }
        if abs(metrics["pose_AP"] - delta[0]) > 1e-7:
            raise ValueError("Interaction does not reproduce the measured scores")
        results.append(
            dict(
                region=i + 1,
                tags=tags,
                effects=metrics,
                delta=float(delta[0]),
                low=float(low),
                high=float(high),
                adjusted_low=float(adjusted_low),
                adjusted_high=float(adjusted_high),
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", action="store_true")
    parser.add_argument("--available", action="store_true")
    cfg = parser.parse_args()
    rows = {tag: receipt(tag) for tag in ANCHORS}
    if not cfg.anchors:
        plan = design()
        if tuple(plan["anchors"]) != ANCHORS:
            raise ValueError("Anchor set has changed")
        sizes = read(OUT / "sizes.json")
        if not cfg.available and read(OUT / "formal.json") != {
            "plan": sha(PLAN),
            "completed": {
                tag: sha(EVIDENCE / (tag + ".json")) for tag in plan["models"]
            },
        }:
            raise ValueError("Incomplete formal measurements")
        for tag in plan["models"]:
            if (EVIDENCE / (tag + ".json")).exists():
                rows[tag] = receipt(tag, sizes)
    draws = sample(rows)
    if cfg.anchors or cfg.available:
        return
    pairs = paired(plan, rows, draws)
    np.savez_compressed(OUT / "paired.npz", **draws)
    write(
        OUT / "outcomes.json",
        {
            "plan": sha(PLAN),
            "results": rows,
            "comparisons": pairs,
            "interactions": interactions(plan, rows, draws),
            "seed": SEED,
            "draws": DRAWS,
            "mamba": read(score_path("w8"))["bytes"],
            "ap_sha": sha(OUT / "paired.npz"),
        },
    )


if __name__ == "__main__":
    main()
