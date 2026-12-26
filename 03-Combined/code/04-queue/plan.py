"""An ordered, finite DAG. Training and measurement are separate from shared B1 jobs."""

from dataclasses import replace

from final06 import coordinate_plan as c
from final06 import coordinate_queue as cq
from final06 import extension_queue as ext
from final06.system_eval import HERE
from final06.worklist import Job

from . import baseball, heads, light
from . import yolo as y
from .shared import OUT

MAIN = OUT / "04-main"
STAGES = (baseball.BATCH, light.STAGE, y.ROOT, MAIN)
ORDER = ("xy", "oks", "joint", "scale", "agree", "dual", "low", "high")
TRIALS = [(s, a, y.name(s, a)) for s in y.SEEDS for a in y.ARMS]


def joint():
    scores = []
    for s, a, n in TRIALS:
        model = y.ROOT / "models" / n
        yield light.limited(
            Job(
                "s16",
                "pack-" + n,
                f"research06.yolo pack {s} {a}",
                (model / "model.json", model / "runtime/SHA256SUMS"),
                after=("train-" + n,),
            )
        )
    for s, a, n in TRIALS:
        yield light.limited(
            Job(
                "s16",
                "detect-" + n,
                f"research06.yolo detect {s} {a}",
                (HERE / "detections" / n / "proof.json",),
                after=("pack-" + n,),
            )
        )
        yield Job(
            "system",
            "crops-" + n,
            f"research06.yolo crops {s} {a}",
            (HERE / "crops" / n / "proof.json",),
            after=("detect-" + n,),
        )
        yield light.limited(
            Job(
                "m04",
                "score-" + n,
                f"research06.yolo score {s} {a}",
                (HERE / "scores" / (n + "-w6467") / "proof.json",),
                after=("crops-" + n,),
            )
        )
        scores.append("score-" + n)
    yield Job(
        "system",
        "compare-roi",
        "research06.analysis",
        tuple(
            y.ROOT / k
            for k in ("effects.json", "geometry.csv", "scores.csv", "RESULTS.md")
        ),
        after=tuple(scores),
    )


def remaining():
    yield from joint()
    jobs = {j.name: j for j in cq.plan() if j.name != "pilot"}
    transfer = {
        j.name: j
        for j in ext.plan()
        if j.name.startswith("pose-") and not j.name.endswith("-vector")
    }
    yield light.limited(jobs.pop("w8-grid"))
    yield jobs.pop("compare-controls")
    for s in c.SEEDS:
        yield replace(jobs.pop(f"prepare-{s}"), quiet=True)
    for arm in ORDER:
        for s in c.SEEDS:
            tag = c.label(s, arm)
            yield replace(jobs.pop("fit-" + tag), quiet=True)
            yield replace(jobs.pop("pack-" + tag), quiet=True)
            yield light.limited(jobs.pop("score-" + tag))
        yield jobs.pop("compare-" + arm)
        if arm in ("xy", "oks"):
            for s in c.SEEDS:
                j = transfer.pop(f"pose-score-{s}-{arm}")
                yield light.limited(replace(j, after=("score-" + c.label(s, arm),)))
        if arm == "oks":
            yield transfer.pop("pose-compare")
    j = transfer.pop("pose-crowds")
    yield replace(j, after=(*j.after, *("compare-" + arm for arm in ORDER)))
    if jobs or transfer:
        raise ValueError("Lost trial")
    for tag in ("s16", "m04"):
        yield Job(
            tag,
            "timing-" + tag,
            f"research06.tables {tag} timing",
            (light.STAGE / (tag + "-timing.json"),),
            9500,
            ("lut-" + tag,),
            True,
        )
    for j in ext.plan():
        if j.name.startswith("stream-"):
            yield j


def groups():
    stages = [list(f()) for f in (baseball.jobs, light.jobs, heads.jobs, remaining)]
    # The smoke test exceeded the shared cap. Reuse its verified exclusive retry.
    if stages[1][-1].name != "pilot":
        raise ValueError("Unexpected light stage")
    stages[1][-1] = replace(cq.plan()[0], quiet=True)
    ids = set()
    paths = set()
    for jobs in stages:
        for j in jobs:
            if j.name in ids or set(j.after) - ids or paths.intersection(j.outputs):
                raise ValueError((j.name, set(j.after) - ids))
            ids.add(j.name)
            paths.update(j.outputs)
    if {j.name for j in cq.plan() + ext.plan()} - ids or len(ids) != 164:
        raise ValueError("Incomplete coverage")
    return stages
