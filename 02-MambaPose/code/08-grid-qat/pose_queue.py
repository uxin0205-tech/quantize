"""Run the pre-declared W4 M04 controls, always in a single foreground process."""

import argparse
import fcntl

from final06.protocol import ROOT, read, sha, write
from final06.system_eval import HERE

from .batch import process
from .control import OUT
from .plan import SEEDS, source
from .pose_plan import ARMS, POSE, freeze, name


def schedule(phase):
    def job(action, args, target):
        return ("mambapose", "pose_fit", [action, *args], target)

    jobs = []
    if phase == "train":
        jobs.append(job("pilot", [], POSE / "pilot.json"))
    for s in SEEDS:
        for arm in ARMS:
            tag = name(arm, s)
            args = [arm, str(s)]
            folder = POSE / "models" / tag
            if phase == "train":
                jobs.extend(
                    [
                        job("fit", args, POSE / "fits" / (tag + ".json")),
                        job("pack", args, folder / "model.json"),
                    ]
                )
            elif phase == "score":
                jobs.append(
                    job(
                        "pose",
                        args,
                        HERE / "scores" / ("compact-" + tag) / "proof.json",
                    )
                )
            else:
                raise ValueError(phase)
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "score"))
    cfg = p.parse_args()
    write(OUT / "protocol.json", source())
    with (OUT / "gpu.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cfg.phase == "score":
            prev = read(OUT / "pose-train-queue.json")
            for item in prev["jobs"]:
                if (
                    item["status"] != "done"
                    or sha(ROOT / item["result"]) != item["sha256"]
                ):
                    raise ValueError("Training not verified")
        freeze()
        process(
            "pose-" + cfg.phase,
            schedule(cfg.phase),
            [
                "pose_queue",
                "pose_plan",
                "pose_grid",
                "pose_fit",
                "plan",
                "control",
                "batch",
            ],
        )


if __name__ == "__main__":
    main()
