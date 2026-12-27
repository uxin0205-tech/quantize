"""Registered group-06 M04 study. Lock all contrasts before opening new task scores."""

from final06 import coordinate_plan as coord
from final06.protocol import ROOT, read, sha, write
from final06.system_eval import HERE

from .control import OUT
from .plan import SEEDS

POSE = OUT / "pose"
START = {"u": "lsq4_lsq4_lsq4_w8", "d": "t4_m4_f4_w8"}
BASELINE = {"u": "lsq4", "d": "mstart"}
ZONES = ("backbone", "ss2d", "transformer")
ARMS = ("us", "uw", "uj", "df", "dm", "ds", "dt", "db", "dr")
ADAPT = {"ds": ("ss2d",), "dt": ("transformer",), "db": ZONES[1:], "dr": ZONES[1:]}
PRIMARY = (("uj", "us"), ("uj", "uw"), ("dm", "df"), ("db", "dm"), ("db", "dr"))
PILOTS = ((0.001, 0.0005), (0.003, 0.00075), (0.009, 0.0015))
EPOCHS = 8
BATCH = 32
LIMIT = 0.25
TRAIN_SAMPLES = 2048


def name(arm, seed):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError((arm, seed))
    return f"p27{arm}{seed}"


def components(arm, seed):
    return [name(arm, seed) + zone for zone in "bst"]


def key(arm, seed):
    return "_".join([*components(arm, seed), "w8"])


def policy(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return {
        "source": START[arm[0]],
        "vary_weight": arm not in ("us", "df"),
        "vary_step": arm != "uw",
        "fixed_code": arm == "df",
        "local": list(ADAPT.get(arm, ())),
        "misalign": arm == "dr",
    }


def data(seed):
    path = coord.inputs(seed)
    pix = path.with_suffix(".npz")
    manifest = path.with_name(f"fit_{seed}_2048_plain.json")
    info = read(manifest)
    p = read(path)
    if (
        p["cache"] != sha(pix)
        or p["seed"] != seed
        or p["input"] != info["input_sha256"]
        or len(info["ids"]) != TRAIN_SAMPLES
        or p["plan"] != sha(coord.OUT / "plan.json")
    ):
        raise ValueError("Changed 06 training crops or teacher")
    return pix, info, p


def protocol():
    inputs = {}
    confirmation = read(ROOT / "runs/m04/adaptive/confirmation.json")
    if confirmation["images"] != 586 or confirmation["crops"] != 1654:
        raise ValueError("Wrong held-out crop count")
    for s in SEEDS:
        _, info, record = data(s)
        ids = info["image_ids"]
        if set(ids).intersection(confirmation["image_ids"]):
            raise ValueError("Overlap with M04 training")
        fit = set(ids[: 3 * len(ids) // 4])
        if (
            sum(i in fit for i in ids) != record["fit"]
            or record["fit"] + record["check"] != TRAIN_SAMPLES
        ):
            raise ValueError("Different holdback")
        inputs[s] = {
            **{k: record[k] for k in ("cache", "input", "fit", "check", "teacher")},
            "receipt": sha(coord.inputs(s)),
            "manifest": sha(coord.inputs(s).with_name(f"fit_{s}_2048_plain.json")),
        }
    files = [
        "adaptive/" + n + ".py"
        for n in (
            "m04_local",
            "m04_qat",
            "m04_block",
            "m04_adjoint",
            "m04_scan_fit",
            "m04_readout",
            "storage",
            "grids",
        )
    ]
    files.extend(
        [
            "m04_integer.py",
            "region_fit.py",
            "integer_ops.py",
            "final06/method_package.py",
            "final06/m04_study.py",
            "adaptive/m04_data.py",
            "final06/system_pose.py",
            "final06/system_eval.py",
        ]
    )
    files.extend("study27/" + n + ".py" for n in ("pose_plan", "pose_grid", "pose_fit"))
    refs = {
        k: sha(HERE / "scores" / f"compact-{v}" / "proof.json")
        for k, v in BASELINE.items()
    }
    doc = {
        "study": sha(OUT / "protocol.json"),
        "design": sha(ROOT / "study27/POSE.md"),
        "confirmation": {
            k: confirmation[k]
            for k in ("crops", "images", "crop_ids", "input_sha256", "split")
        },
        "stage": sha(HERE / "crops/compact/proof.json"),
        "parents": refs,
        "inputs": inputs,
        "modes": {a: policy(a) for a in ARMS},
        "epochs": EPOCHS,
        "final_only": True,
        "batch": BATCH,
        "ratio": [1 - LIMIT, 1 + LIMIT],
        "objective": "vector",
        "trials": PILOTS,
        "screen_steps": 48,
        "screen_seed": SEEDS[0],
        "artifacts": {p: sha(ROOT / p) for p in files},
        "primary": PRIMARY,
        "draws": 10000,
        "draw_seed": 1213,
        "alpha": 0.05 / len(PRIMARY),
    }
    return doc


def freeze():
    p = POSE / "protocol.json"
    write(p, protocol())
    return sha(p)
