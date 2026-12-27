"""Freeze training, controls and the external validation before any model selection."""

from final06.protocol import ROOT, SOURCE, read, sha, write
from final06.system_eval import HERE, lock

from .control import OUT

YOLO = OUT / "neck"
PARENT = "p6_lsq4_t6_z1fp"
TEACHER = "p6_w8_t6_z1fp"
SEEDS = (1221, 1222, 1223)
ARMS = ("scale", "weight", "joint", "person", "roll")
LABEL = dict(zip(ARMS, "swjpr", strict=True))
EPOCHS = 4
TRAIN = 192
HOLDOUT = 64
BATCH = 2
OCH = (
    ROOT.parent
    / "mambapose/workspace/architechure_research/PIF/reference/datasets/ochuman"
)
DATA = OCH / "annotations/ochuman_coco_format_test_range_0.00_1.00.json"


def name(arm, seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    return "n27" + LABEL[arm] + str(seed)


def source():
    meta = lock()
    if meta != read(HERE / "sources.json"):
        raise ValueError("system integrity")
    legacy = ROOT.parent / "yolo/yolo_quantize"
    refs = [
        ROOT / "region_fit.py",
        ROOT / "research06/yolo.py",
        ROOT / "adaptive/storage.py",
        ROOT / "integer_ops.py",
        ROOT / "s16_integer.py",
        legacy / "src/yolo_quantize/qat_weights.py",
        legacy / "src/yolo_quantize/quantizers.py",
        legacy
        / "artifacts/queues/full-model-continuous-0907/generated/detect-predictor-ls-sd4-recovery-qat-plan.json",
        legacy / "docs/reports/2026-09-07-continuous-qat-recovery-results.md",
        legacy.parent / "README.md",
        HERE / "sources.json",
        HERE / "scores/ynlsq4-w6467/proof.json",
        HERE / "scores/compact-w6467/proof.json",
    ]
    return {
        "system": meta["base"]["commit"],
        "inputs": {k: v[1] for k, v in SOURCE.items()},
        "hashes": {str(f.relative_to(ROOT.parent)): sha(f) for f in refs},
        "teacher": TEACHER,
        "student": PARENT,
        "seeds": SEEDS,
        "training_seed": 1221,
        "fit": TRAIN,
        "holdout": HOLDOUT,
        "epochs": EPOCHS,
        "batch": BATCH,
        "modes": ARMS,
        "region": "neck",
        "other_regions": "frozen",
        "widths": [6, 4, 6, 6],
        "contrasts": [
            ["joint", "scale"],
            ["joint", "weight"],
            ["person", "joint"],
            ["person", "roll"],
        ],
        "paired_image_draws": 10000,
        "draw_seed": 1213,
        "alpha_per_contrast": 0.0125,
        "terminal_epoch": EPOCHS,
        "external": {
            "test": sha(DATA),
            "manifest": sha(OCH / "manifest.json"),
            "n": 2231,
            "exclude_secondary": [1194],
            "pose_controls": ["compact-vector", "compact-scale"],
            "inference": "B1 Joint4 0.25, original source geometry",
            "fit_allowed": False,
        },
    }


if __name__ == "__main__":
    obj = source()
    write(OUT / "protocol.json", obj)
    print("Frozen study", obj["system"], len(obj["hashes"]), obj["external"]["test"])
