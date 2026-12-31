"""Audit all three seeds of each existing YOLO fusion QAT method, separately from PTQ."""

from statistics import mean, stdev

from final06.protocol import RUN, read, sha
from final06.system_eval import BASE, HERE

from .design import COLUMNS
from .trade import REFERENCE_LIMIT, SYSTEM_AP
from .validate import det_path, score_path

LEGACY = RUN / "study27/neck"
ARMS = {
    "s": "只學步階",
    "w": "只學權重",
    "j": "權重和步階",
    "p": "人物加權",
    "r": "權重圖移位",
}
SEEDS = (1221, 1222, 1223)


def receipts(tag):
    return {
        "deployment": LEGACY / "models" / tag / "model.json",
        "detection": det_path(tag),
        "person": LEGACY / "person" / tag / (BASE + "-scores.json"),
        "pose": score_path(tag),
        "sports": LEGACY / "baseball" / (tag + ".json"),
    }


def readback(tag, files, w8, pose, source):
    model, det, person, run, sports = (
        files[k] for k in ("deployment", "detection", "person", "pose", "sports")
    )
    scores = run["scores"]
    if (
        model["profile"] != tag
        or model["key"] != f"p6_{tag}_t6_z1fp"
        or model["key"] != sports["key"]
        or model["bytes"] != det["bytes"]
        or model["qms"] != det["qms"]
        or model["qms"] != sports["qms"]
        or model["reduction"]["sha256"] != sports["single_class_sha256"]
        or model["manifest"] != det["manifest"]
        or run["s16"] != tag
        or run["m04"] != "w6467"
        or run["qms"] != pose["qms"]
        or run["bytes"] != pose["bytes"]
        or det["source"] != source
        or run["source"] != source
        or det["images"] != 5000
        or scores["images"] != 5000
        or det["boxes_sha256"] != person["source_sha"]
        or det["boxes"] != scores["boxes"]
        or det["threshold"] != 0.25
        or scores["box_threshold"] != 0.25
        or det["batch"] != 1
        or run["batch"] != 1
        or run["joint_group"] != 4
        or det["with_fp_opcode"]
        or run["with_fp_opcode"]
        or sports["bbat"]["images"] != 683
        or sports["mlb"]["images"] != 408
    ):
        raise ValueError(("Incompatible prior results", tag))
    b = sports["bbat"]
    mlb = sports["mlb"]
    m = {
        "person_AP": person["result"]["AP"],
        "ball_AP": 100 * b["ball_ap"]["AP50_95"],
        "bat_AP": 100 * b["bat_ap"]["AP50_95"],
        "ball_F1": 100 * b["ball"]["f1"],
        "bat_F1": 100 * b["bat"]["f1"],
        "endpoints": 100 * b["points"]["point10"] / b["points"]["visible"],
        "mlb_AP": 100 * mlb["ball_ap"]["AP50_95"],
        "mlb_F1": 100 * mlb["ball"]["f1"],
    }
    drops = {k: max(0, w8[k] - m[k]) for k in COLUMNS}
    worst = max(drops, key=drops.get)
    ok = (
        SYSTEM_AP - scores["AP"] <= REFERENCE_LIMIT[0]
        and drops[worst] <= REFERENCE_LIMIT[1]
    )
    return dict(
        tag=tag,
        pose_AP=scores["AP"],
        bytes=model["bytes"],
        peak=drops[worst],
        weak=worst,
        ok=ok,
        **m,
    )


def audit(w8):
    source = sha(HERE / "sources.json")
    pose = read(score_path("w8"))
    history = {}
    for code, title in ARMS.items():
        series = []
        for seed in SEEDS:
            tag = f"n27{code}{seed}"
            docs = {n: read(p) for n, p in receipts(tag).items()}
            if (
                docs["deployment"]["qms"]
                != sha(LEGACY / "models" / tag / "runtime/models" / (tag + ".qms"))
                or docs["pose"]["inputs"] != sha(HERE / "crops" / tag / "proof.json")
                or read(HERE / "crops" / tag / "proof.json")["boxes"]
                != docs["detection"]["boxes_sha256"]
                or docs["pose"]["matches"]
                != sha(score_path(tag).with_name(BASE + "-matches.npz"))
                or docs["pose"]["outputs"]
                != sha(score_path(tag).with_name("outputs.npz"))
            ):
                raise ValueError(("Detached QAT evidence", tag))
            series.append(readback(tag, docs, w8, pose, source))
        values = [r["pose_AP"] for r in series]
        history[code] = dict(
            title=title,
            rows=series,
            pose_AP=mean(values),
            sd=stdev(values),
            bytes=mean(r["bytes"] for r in series),
            ok=sum(r["ok"] for r in series),
            peak=mean(r["peak"] for r in series),
            average={k: mean(r[k] for r in series) for k in COLUMNS},
        )
    return history
