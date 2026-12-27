"""Supportive person-box effects and training-to-person-to-pose associations."""

import argparse

import numpy as np

from final06.protocol import RUN, read, sha, write
from final06.system_eval import BASE, HERE, LABELS, scoring

from . import baseball
from . import plan as y
from .estimate import DRAWS, ROOT, SEED, SEEDS, Y_ARCHIVE, human, interval, trials
from .resampling import sampled, verified


def association(t):
    names = tuple(t)
    a = np.stack([t[k] for k in names])

    # Average ranks for ties. Associations describe these 15 runs only.
    def rank(f):
        return (f[:, None] > f).sum(1) + 0.5 * ((f[:, None] == f).sum(1) - 1)

    if a.shape != (3, 15) or not np.isfinite(a).all():
        raise ValueError("Missing data")
    r = np.corrcoef(np.stack([rank(v) for v in a]))
    if not np.isfinite(r).all():
        raise ValueError("Unidentifiable association")
    return {"variables": names, "spearman": r.tolist(), "runs": len(a[0])}


def analyze(partial=False):
    scorer = scoring()[1]
    refs = ("ynlsq4", "compact")
    labels = LABELS.with_name("instances_val2017.json")
    pairs = read(y.OUT / "protocol.json")["contrasts"]
    models = [row for row in trials("yolo") if row[1] is not None or row[0] in refs]
    with np.load(
        HERE / "scores/compact-w6467" / (BASE + "-matches.npz"), allow_pickle=False
    ) as f:
        ids = f["image_ids"]
    truth = None
    arrays = {}
    entries = []
    for arm, s, det, _ in models:
        path = (RUN / "thesis" if det in Y_ARCHIVE else y.YOLO) / "person" / det
        if partial and not (path / (BASE + "-scores.json")).is_file():
            continue
        b = HERE / "detections" / det
        bh = sha(b / "boxes.json")
        if bh != read(b / "proof.json")["boxes_sha256"]:
            raise ValueError("Changed person files")
        a, scores, digest = verified(path, bh, labels, scorer.weighted_ap)
        if truth is None:
            truth = a["gt"]
        if not (
            np.array_equal(a["image_ids"], ids)
            and np.array_equal(truth, a["gt"])
            and len(ids) == 5000
            and a["gt"].sum() == 10777
        ):
            raise ValueError("Person and pose draw order inconsistent")
        arrays[arm, s] = sampled("person-" + det, a, digest, scorer.weighted_ap)
        entries.append(
            {"det": det, "arm": arm, "seed": s, "matches": digest, **human(det, scorer)}
        )
        print(det, scores["AP"], flush=True)
    if partial:
        return entries

    def values(arm):
        if arm in refs:
            return np.broadcast_to(arrays[arm, None], (len(SEEDS), DRAWS + 1))
        return np.stack([arrays[arm, s] for s in SEEDS])

    effects = {
        a + "-" + b: interval(values(a) - values(b))
        for a, b in [*pairs, *[(a, b) for a in y.ARMS for b in refs]]
    }
    fitted = {r["tag"]: r for r in read(y.YOLO / "audit.json")["fits"]}
    pose = {r["det"]: r for r in read(ROOT / "yolo.json")["rows"]}
    feature, person, ap = [], [], []
    for rec in entries:
        det = rec["det"]
        row = pose[det]
        if row["person_AP"] != rec["person_AP"]:
            raise ValueError("Changed detector AP")
        rec["pose_AP"] = row["AP"]
        if rec["seed"] is not None:
            f = fitted[det]
            if f["qms"] != row["det_sha"]:
                raise ValueError("Model training and analysis differ")
            rec["holdout_feature"] = f["curves"][-1][0]
            feature.append(rec["holdout_feature"])
            person.append(rec["person_AP"])
            ap.append(rec["pose_AP"])
    result = {
        "rows": entries,
        "effects": effects,
        "images": 5000,
        "gt": 10777,
        "paired": True,
        "draws": DRAWS,
        "draw_seed": SEED,
        "secondary": True,
        "association": association(
            {"feature": feature, "box_AP": person, "pose_AP": ap}
        ),
    }
    write(ROOT / "person.json", result)
    print(result["association"])
    return result


def sport():
    entries = []
    for tag in baseball.ALL:
        row = baseball.checked(tag)
        b = row["bbat"]
        m = row["mlb"]["ball"]
        if (
            m["threshold"] != 0.275
            or abs(m["f1"] - 2 * m["tp"] / (m["pred"] + m["gt"])) > 1e-10
        ):
            raise ValueError("Unexpected MLB threshold or F1")
        if tag == baseball.REFERENCE:
            arm, s = tag, None
        else:
            ((arm, s),) = [(k, i) for k in y.ARMS for i in SEEDS if y.name(k, i) == tag]
        if row["qms"] != read(HERE / "detections" / tag / "proof.json")["qms"]:
            raise ValueError("Changed model")
        entries.append(
            {
                "det": tag,
                "arm": arm,
                "seed": s,
                "BBAT_ball_AP": 100 * b["ball_ap"]["AP50_95"],
                "BBAT_bat_AP": 100 * b["bat_ap"]["AP50_95"],
                "MLB_ball_F1": 100 * m["f1"],
                "MLB_ball_TP": m["tp"],
                "MLB_ball_FP": m["pred"] - m["tp"],
                "MLB_ball_FN": m["gt"] - m["tp"],
                "sha256": sha(baseball.DIR / (tag + ".json")),
            }
        )
    write(
        ROOT / "baseball.json",
        {
            "rows": entries,
            "units": "percentage points",
            "BBAT_images": 683,
            "MLB_images": 408,
            "MLB_threshold": 0.275,
            "sources": sha(baseball.DIR / "sources.json"),
        },
    )
    print("Checked", len(entries), "paired sport evaluations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--baseball", action="store_true")
    a = p.parse_args()
    if a.baseball:
        sport()
    else:
        analyze(a.partial)
