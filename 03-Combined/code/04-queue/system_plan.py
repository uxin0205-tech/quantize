"""Predeclared official 06 comparisons. No selection based on COCO validation AP."""

from .protocol import RUN
from .worklist import Job

HERE = RUN / "system"
DETECTORS = {
    "reference": "原始 S16 人框",
    "w8": "S16 8／8／8／8",
    "compact": "S16 6／4／6／6",
    "balanced": "S16 7／4／7／7",
    "research": "S16 6／6／5／6",
}
POSES = {
    "w8": ("8／8／8／8", "整數基準"),
    "w6467": ("6／4／6／7", "平衡版"),
    "w5447": ("5／4／4／7", "精簡版"),
    "w4447": ("4／4／4／7", "小型版"),
    "uniform4": ("4／4／4／8", "等距取整"),
    "lsq4": ("4／4／4／8", "LSQ 學習尺度"),
    "table4": ("4／4／4／8", "分區碼表"),
    "feature4": ("4／4／4／8", "特徵加權"),
    "bit-combined": ("4／4／4／8", "SS2D 時間校正"),
    "previous": ("3／3／3／8", "原倍率訓練"),
    "qa_x": ("3／3／3／8", "碼表方向校正"),
    "parent": ("3／3／3／8", "本輪訓練起點"),
    "fit-pair": ("3／3／3／8", "骨幹與 SS2D 合訓"),
    "vector": ("3／3／3／8", "關節向量對齊"),
    "spatial": ("3／3／3／8", "距離與信心加權"),
    "rolled": ("3／3／3／8", "位置錯開對照"),
}
METHODS = ("uniform4", "lsq4", "table4", "feature4")
FACTORS = ("w8-w8", "compact-w6467", "compact-w8", "w8-w6467")


def plan():
    jobs = []

    def add(tag, name, module, output, after=(), mem=0):
        deps = set(after) - {j.name for j in jobs}
        if deps or name in {j.name for j in jobs}:
            raise ValueError((name, deps))
        jobs.append(
            Job(tag, name, "final06." + module, (HERE / output,), mem, tuple(after))
        )

    def detect(name):
        add(
            "s16",
            "detect-" + name,
            "system_detect " + name,
            "detections/" + name + "/proof.json",
            ["reference"],
            7800,
        )
        add(
            "m04",
            "crops-" + name,
            "system_eval prepare " + name,
            "crops/" + name + "/proof.json",
            ["detect-" + name],
        )

    def pose(det, m):
        name = det + "-" + m
        deps = ["crops-" + det]
        if m in METHODS:
            deps.append("methods")
        add(
            "m04",
            "score-" + name,
            f"system_pose {det} {m}",
            "scores/" + name + "/proof.json",
            deps,
            5600,
        )

    add("system", "reference", "system_eval reference", "reference.json")
    add(
        "m04",
        "crops-reference",
        "system_eval prepare reference",
        "crops/reference/proof.json",
        ["reference"],
    )
    for m in ("w8", "w6467"):
        pose("reference", m)
    detect("w8")
    pose("w8", "w8")
    detect("compact")
    pose("compact", "w6467")
    pose("compact", "w8")
    pose("w8", "w6467")
    add(
        "system",
        "interaction",
        "system_stats core",
        "core.json",
        ["score-" + n for n in FACTORS],
    )
    add("m04", "methods", "system_methods", "methods/models.json", ["reference"], 5400)
    for model in (*METHODS, "bit-combined", "w4447", "w5447"):
        pose("compact", model)
    for det in ("balanced", "research"):
        detect(det)
        pose(det, "w6467")
    for model in (
        "previous",
        "qa_x",
        "parent",
        "fit-pair",
        "vector",
        "spatial",
        "rolled",
    ):
        pose("compact", model)
    add(
        "system",
        "paired",
        "system_stats all",
        "paired.json",
        [j.name for j in jobs if j.name.startswith("score-")],
    )
    return jobs
