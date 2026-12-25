"""Fixed four-region, three-seed M04 experiment. No score-dependent changes of arms."""

from pathlib import Path

from .protocol import BASE, PUB, ROOT, RUN, read, sha
from .system_eval import HERE, lock

SITE = RUN / "thesis/sites"
PRIOR = RUN / "m04/study"
PREVIOUS = RUN / "thesis/ablation"
PARENT = "t3_m3_t3_w8"
SEEDS = (1221, 1222, 1223)
ARMS = {
    "vector": "向量",
    "plain": "等權",
    "spatial": "格心距離",
    "decoded": "回歸座標距離",
    "permuted": "權重錯位",
}
OLD = ("vector", "plain", "spatial")
TRIALS = [(s, a) for s in SEEDS for a in ARMS]
NEW = [(s, a) for s, a in TRIALS if not (s == 1221 and a in OLD)]
SCORE = [(1221, "plain"), *NEW]
WEIGHTS = {"parent": PARENT, "vector": "fzavb_fzavs_fzavt_w8", "w8": BASE}
ARMS_CODE = dict(zip(ARMS, "vpgdr", strict=True))
CODE = Path(__file__).parent


def label(seed, arm):
    if (seed, arm) not in TRIALS:
        raise ValueError((seed, arm))
    return f"site{seed}{ARMS_CODE[arm]}" if (seed, arm) in NEW else arm


def prefix(seed, arm):
    return f"sc{seed}{ARMS_CODE[arm]}"


def key(seed, arm):
    if (seed, arm) not in NEW:
        return read(PRIOR / "decision.json")["methods"][arm]
    return "_".join([prefix(seed, arm) + "v" + k for k in "bst"] + ["w8"])


def folder(seed, arm):
    return SITE / "models" / label(seed, arm)


def training(seed, arm):
    if (seed, arm) in NEW:
        return SITE / "training" / (label(seed, arm) + ".json")
    return PRIOR / "training" / (arm + ".json")


def score_dir(seed, arm):
    return HERE / "scores" / ("compact-" + label(seed, arm))


def sources():
    if lock() != read(HERE / "sources.json"):
        raise ValueError("Unexpected 06 system revision")
    start = read(PRIOR / "start.json")
    if (
        start["start"],
        start["loss"],
        start["lambda"],
        start["epochs"],
        start["n"],
        start["batch"],
    ) != (PARENT, sha(CODE / "competition.py"), 0.2, 8, 2048, 32):
        raise ValueError("Previous experiment differs")
    files = [
        HERE / "sources.json",
        HERE / "crops/compact/proof.json",
        PRIOR / "start.json",
        PRIOR / "decision.json",
        PRIOR / "encoding.json",
        PREVIOUS / "plan.json",
        ROOT / "m04_integer.py",
        ROOT / "integer_ops.py",
        *(
            ROOT / "adaptive" / (n + ".py")
            for n in (
                "m04_local",
                "m04_data",
                "m04_qat",
                "m04_readout",
                "m04_scan_fit",
                "m04_block",
                "storage",
            )
        ),
        *(
            CODE / (n + ".py")
            for n in (
                "joint4",
                "pose_reader",
                "competition",
                "site_readout",
                "site_plan",
                "site_diagnose",
                "site_train",
                "site_results",
                "site_queue",
                "ablation_analysis",
                "system_stats",
                "system_pose",
                "method_package",
            )
        ),
    ]
    for arm in OLD:
        prev = read(training(1221, arm))
        qms = PUB / "06-m04-qat/models" / (arm + ".qms")
        if (
            prev["key"] != key(1221, arm)
            or prev["start"] != PARENT
            or prev["loss"] != start["loss"]
            or sha(qms) != read(PRIOR / "encoding.json")[arm]["file_sha256"]
        ):
            raise ValueError("Prior control not reproducible: " + arm)
        files.extend([training(1221, arm), qms])
        if (1221, arm) not in SCORE:
            path = score_dir(1221, arm) / "proof.json"
            evidence = read(path)
            if (
                evidence["qms"] != sha(qms)
                or evidence["inputs"] != sha(HERE / "crops/compact/proof.json")
                or evidence["with_fp_opcode"]
            ):
                raise ValueError("Prior detector or model differs")
            files.append(path)
    files.extend(ROOT / "runs/m04/adaptive/bank" / m / "ints.npz" for m in ("t3", "m3"))
    return {str(file.relative_to(ROOT)): sha(file) for file in files}


def validate():
    plan = read(SITE / "plan.json")
    if plan["sources"] != sources():
        raise ValueError("Input or experimental code changed after scheduling")
    return plan
