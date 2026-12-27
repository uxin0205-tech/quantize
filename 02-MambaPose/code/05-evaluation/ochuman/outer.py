"""The fixed, finite external evaluation queue, ordered by detector."""

import fcntl

from final06.protocol import read, sha, write
from final06.system_eval import HERE

from .batch import process
from .control import OUT
from .holdout import DETECTORS, EXP, GT, TRIALS, original
from .plan import source


def schedule():
    info = read(EXP / "audit.json")
    truth = EXP / "crops" / GT / "proof.json"
    if (
        info["models"] != original()
        or info["comparisons"] != [list(item) for item in TRIALS]
        or read(truth)["n"] != 3819
        or read(truth)["source"] != sha(HERE / "sources.json")
        or read(truth)["boxes"] != sha(EXP / "detections" / GT / "boxes.json")
    ):
        raise ValueError(
            "First verify OCHuman, the original bundles and fixed GT crops"
        )
    jobs = []
    for det in (*DETECTORS, GT):
        if det != GT:
            for env, action, part in (
                ("yolo", "detect", "detections"),
                ("cpu", "crop", "crops"),
            ):
                jobs.append(
                    (env, "external", [action, det], EXP / part / det / "proof.json")
                )
        for key, tag in TRIALS:
            if key == det:
                jobs.append(
                    (
                        "mambapose",
                        "external",
                        ["pose", det, tag],
                        EXP / "scores" / f"{det}-{tag}" / "proof.json",
                    )
                )
    return jobs


if __name__ == "__main__":
    write(OUT / "protocol.json", source())
    with (OUT / "gpu.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process(
            "external",
            schedule(),
            ["outer", "holdout", "external", "plan", "control", "batch"],
        )
