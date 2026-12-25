"""Frozen controls and independent paths for direct, same-site M04 supervision."""

from . import site_plan as prev
from .protocol import PUB, ROOT, RUN, read, sha
from .system_eval import HERE

OUT = RUN / "thesis/coordinates"
SEEDS = prev.SEEDS
PARENT = prev.PARENT
RATIO = 0.25
STRENGTH = {"low": 0.10, "high": 0.50}
ARMS = {"xy": "同格座標", "joint": "關節敏感度", "scale": "人體尺度", "oks": "同格 OKS"}
ARMS.update(
    {
        "low": "弱座標監督",
        "high": "強座標監督",
        "agree": "只教選格一致處",
        "dual": "選格加座標",
    }
)
CONTROLS = {"vector": "向量基準", "decoded": "選格距離加權"}
TRIALS = [(s, a) for a in ARMS for s in SEEDS]
SIGMAS = [
    0.026,
    0.025,
    0.025,
    0.035,
    0.035,
    0.079,
    0.079,
    0.072,
    0.072,
    0.062,
    0.062,
    0.107,
    0.107,
    0.087,
    0.087,
    0.089,
    0.089,
]


def label(seed, arm):
    if arm in CONTROLS:
        return prev.label(seed, arm)
    if (seed, arm) not in TRIALS:
        raise ValueError((seed, arm))
    return f"cr{seed}{arm[0]}"


def key(seed, arm):
    return "_".join([label(seed, arm) + "v" + k for k in "bst"] + ["w8"])


def folder(seed, arm):
    return OUT / "models" / label(seed, arm)


def training(seed, arm):
    return OUT / "training" / (label(seed, arm) + ".json")


def score_dir(seed, arm):
    return HERE / "scores" / ("compact-" + label(seed, arm))


def inputs(seed):
    return OUT / "inputs" / f"seed-{seed}.json"


def sources():
    prev.validate()
    data = HERE / "detections/compact/proof.json"
    det = read(data)
    if (
        det["images"],
        det["boxes"],
        det["batch"],
        det["with_fp_opcode"],
        det["threshold"],
        det["source"],
    ) != (5000, 10750, 1, 0, 0.25, sha(HERE / "sources.json")):
        raise ValueError("Different YOLO inputs")
    files = [
        data,
        prev.SITE / "plan.json",
        prev.SITE / "effects.json",
        HERE / "scores/compact-w8/proof.json",
        HERE / "reference.json",
        *(
            ROOT / "final06" / (name + ".py")
            for name in (
                "coordinate_plan",
                "coordinate_loss",
                "coordinate_train",
                "coordinate_queue",
                "coordinate_results",
                "queue",
                "m04_study",
                "system_eval",
                "protocol",
                "pose_bundle",
                "runtime",
            )
        ),
    ]
    for seed in SEEDS:
        files.extend(
            [
                prev.SITE / "inputs" / f"teacher-{seed}.json",
                prev.SITE / "inputs" / f"fit_{seed}_2048_plain.json",
            ]
        )
        for arm in CONTROLS:
            name = label(seed, arm)
            qms = (
                (
                    PUB / "06-m04-qat"
                    if name == "vector"
                    else prev.folder(seed, arm) / "runtime"
                )
                / "models"
                / (name + ".qms")
            )
            proof = score_dir(seed, arm) / "proof.json"
            if sha(qms) != read(proof)["qms"]:
                raise ValueError("Control weights changed")
            files.extend([qms, proof, prev.training(seed, arm)])
    return {str(file.relative_to(ROOT)): sha(file) for file in files}


def validate():
    plan = read(OUT / "plan.json")
    if plan["sources"] != sources():
        raise ValueError("Changed inputs or experimental code")
    return plan
