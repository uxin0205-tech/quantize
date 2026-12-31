"""Fixed comparisons. No downstream pose or baseball validation scores enter the rankings."""

from final06.protocol import BASE, RUN, ZONES

OUT = RUN / "stepwise"
Z = ZONES["s16"]
SEED = 1220
TRITS = ("exact", "paper", "filter", "group", "aware")
GROUPS = {
    2: (*TRITS, "quad"),
    3: ("w3", "n3", "p3", "l3", "t3"),
    4: ("w4", "lsq4", "sd4", "lssd4", "g4", "f4", "j4", "h4", "p4", "n4", "l4", "t4"),
    5: ("w5", "lsq5", "n5", "p5", "l5", "t5"),
    6: ("w6", "g6", "f6", "j6", "h6", "p6", "n6", "l6", "t6"),
    7: ("w7", "g7", "f7", "j7", "h7", "p7", "n7", "l7", "t7"),
}
BITS = {m: n for n, methods in GROUPS.items() for m in methods}
BITS["w8"] = 8
TRACKS = {"free": None, "balanced": (7, 4, 7, 7), "compact": (6, 4, 6, 6)}
ALPHA = 0.65
COST = 0.35
VIEWS = ("dev", "mirror")
COLUMNS = (
    "ball_AP",
    "ball_F1",
    "bat_AP",
    "bat_F1",
    "endpoints",
    "person_AP",
    "mlb_AP",
    "mlb_F1",
)


def alias(m):
    # Do not collide with keys from the historical multi-source score cache.
    return m if m == "w8" else "v" + m


def physical(key):
    return "_".join(alias(m) for m in key.split("_"))


def replace(key, i, method):
    parts = key.split("_")
    parts[i] = method
    return "_".join(parts)


def rank(row):
    return row["score"], row["model_bytes"], row["method"]


def decision(data, stage, ref):
    # For person the other branch is invariant. Allow gains over W8 to break floor ties.
    if stage == 2:
        return ref["person_AP"] - data["person_AP"]
    keys = [k for k in COLUMNS if stage != 3 or k != "person_AP"]
    drops = [max(0.0, ref[k] - data[k]) for k in keys]
    return sum(drops) / len(drops) + COST * max(drops)


def specification():
    return {
        "zones": Z,
        "initial": BASE,
        "groups": GROUPS,
        "ternary": TRITS,
        "tracks": TRACKS,
        "views": VIEWS,
        "original_weight": ALPHA,
        "worst_weight": COST,
        "columns": COLUMNS,
        "training_seed": SEED,
        "calibration_per_source": 128,
        "fitting_steps": 24,
        "order": "keep previous winners, change this region only, future W8",
        "selection": "free: all compressed candidates, fixed: current width only. W8 control only",
        "rank": "weighted dev and mirror loss then trimmed archive bytes then method id",
        "loss": ["mean positive loss + 0.35 max over all 8"] * 2
        + [
            "signed person AP loss",
            "mean positive loss + 0.35 max over 7 sport metrics",
        ],
        "A": "original dynamic grouped A8, full fixed-point boundaries",
        "pose": "frozen W6467 B1 Joint4 at threshold 0.25, 5000 images after lock",
        "controls": [
            "W8",
            "same bits all T when defined",
            "best ternary substitution per zone",
        ],
        "bootstrap": {"seed": 1213, "draws": 10000},
    }
