"""Two prespecified comparisons using simultaneous S16 and M04 substitutions."""

import fcntl

from final06.protocol import read, sha
from final06.system_eval import HERE

from . import plan as y
from . import pose_plan as m
from .batch import process
from .control import OUT


def comparisons():
    yield ("ynlsq4", "lsq4")
    for s in y.SEEDS:
        j = y.name("joint", s)
        u = m.name("uj", s)
        yield j, "lsq4"
        yield "ynlsq4", u
        yield j, u
        yield j, m.name("db", s)


def score(det, label):
    from final06.system_pose import run

    from .pose_fit import checked

    if (det, label) not in set(comparisons()):
        raise ValueError("Unplanned pair")
    bundle = None
    if label != "lsq4":
        ((arm, seed),) = [
            (a, s) for s in y.SEEDS for a in ("uj", "db") if m.name(a, s) == label
        ]
        _, bundle = checked(arm, seed, True)
    ref = read(HERE / "scores" / ("compact-" + label) / "proof.json")
    baseline = read(HERE / "scores" / (det + "-w6467") / "proof.json")
    if baseline["inputs"] != sha(HERE / "crops" / det / "proof.json"):
        raise ValueError("Human crops differ between comparisons")
    run(det, label, bundle=bundle)
    rec = read(HERE / "scores" / (det + "-" + label) / "proof.json")
    if (
        any(
            rec[k] != ref[k]
            for k in (
                "source",
                "m04",
                "qms",
                "bytes",
                "manifest",
                "batch",
                "joint_group",
                "with_fp_opcode",
            )
        )
        or rec["inputs"] != baseline["inputs"]
    ):
        raise ValueError("Changed pairing")


def schedule():
    return [
        (
            "mambapose",
            "pose_fit",
            ["pair", d, p],
            HERE / "scores" / f"{d}-{p}" / "proof.json",
        )
        for d, p in comparisons()
    ]


if __name__ == "__main__":
    with (OUT / "gpu.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m.freeze()
        process(
            "combined",
            schedule(),
            [
                "combination",
                "pose_fit",
                "pose_grid",
                "pose_plan",
                "plan",
                "batch",
                "control",
            ],
        )
