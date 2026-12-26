"""Use captured tensors to train individual heads on CPU while a paired control is scored."""

from final06.protocol import read, sha, write
from final06.queue import execute
from final06.worklist import Job

from . import yolo as y
from .light import monitor


def jobs():
    yield Job(
        "s16",
        "roi-capture",
        "research06.shared roi-capture research06.yolo capture",
        (y.ROOT / "box.json", y.FEATURES),
        20992,
    )
    for s in y.SEEDS:
        for arm in y.ARMS:
            n = y.name(s, arm)
            yield Job(
                "s16",
                "train-" + n,
                f"research06.yolo train {s} {arm}",
                (y.ROOT / "fits" / (n + ".json"),),
                after=("roi-capture",),
            )


def main():
    from pathlib import Path

    plan = list(jobs())
    if read(y.ROOT / "box.json")["features"] != sha(y.FEATURES):
        raise ValueError("Expected a complete capture")
    write(
        y.ROOT / "plan.json",
        {
            "source": sha(Path(y.__file__)),
            "order": [j.cmd for j in plan],
            "samples": 256,
            "epochs": 8,
            "batch": 16,
            "selection": "last",
            "seed": list(y.SEEDS),
            "primary": ["crop-equal", "crop-shuffle"],
            "draws": 10000,
            "draw_seed": 1213,
            "confidence": 0.975,
            "detector": "compact",
            "pose": "w6467",
        },
    )
    return execute(plan, directory=y.ROOT, heartbeat=lambda: monitor(y.ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
