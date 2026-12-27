"""Run one explicit finite experiment list, serially and in the foreground."""

import argparse
import fcntl
import os
import subprocess
import time
from pathlib import Path

from final06.protocol import ROOT, read, sha, write
from final06.system_eval import HERE

from .control import OUT, current, launch
from .plan import ARMS, SEEDS, YOLO, name, source


def study(phase):
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            tag = name(arm, seed)
            model = YOLO / "models" / tag / "model.json"
            if phase == "train":
                rows.extend(
                    [
                        (
                            "yolo",
                            "neck",
                            ["fit", arm, str(seed)],
                            YOLO / "fits" / (tag + ".json"),
                        ),
                        ("yolo", "neck", ["pack", arm, str(seed)], model),
                    ]
                )
            elif phase == "score":
                if not model.is_file():
                    raise ValueError("Complete training before evaluation")
                rows.extend(
                    [
                        (
                            "yolo",
                            "stage",
                            ["detect", tag],
                            HERE / "detections" / tag / "proof.json",
                        ),
                        (
                            "cpu",
                            "stage",
                            ["crop", tag],
                            HERE / "crops" / tag / "proof.json",
                        ),
                        (
                            "mambapose",
                            "stage",
                            ["pose", tag],
                            HERE / "scores" / (tag + "-w6467") / "proof.json",
                        ),
                    ]
                )
    return rows


def cpu(mod, args):
    folder = OUT / "tasks"
    folder.mkdir(exist_ok=True, parents=True)
    f = folder / ("-".join([mod, *args]) + ".log")
    with f.open("a") as fp:
        subprocess.run(
            [
                str(ROOT.parent / "mambapose/.venv/bin/python"),
                "-B",
                "-u",
                "-m",
                "study27." + mod,
                *args,
            ],
            stdout=fp,
            stderr=subprocess.STDOUT,
            check=True,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            ),
        )


def process(phase, rows, files):
    ledger = OUT / (phase + "-queue.json")
    plan = {
        "phase": phase,
        "protocol": sha(OUT / "protocol.json"),
        "sources": {n: sha(Path(__file__).with_name(n + ".py")) for n in files},
        "jobs": [
            {
                "env": env,
                "module": mod,
                "args": args,
                "result": str(f.relative_to(ROOT)),
            }
            for env, mod, args, f in rows
        ],
    }
    write(OUT / (phase + "-plan.json"), plan)
    lock = sha(OUT / (phase + "-plan.json"))
    state = (
        read(ledger)
        if ledger.exists()
        else {
            "plan": lock,
            "started": current(),
            "jobs": [{**s, "status": "pending"} for s in plan["jobs"]],
        }
    )
    if state["plan"] != lock:
        raise ValueError("Source changed")

    def sync():
        state["updated"] = current()
        write(ledger, state, mutable=True)

    for num, ((env, mod, args, f), j) in enumerate(
        zip(rows, state["jobs"], strict=True), start=1
    ):
        if any(
            sha(Path(__file__).with_name(n + ".py")) != sig
            for n, sig in plan["sources"].items()
        ):
            raise ValueError("Unexpected modification during active batch")
        if j["status"] == "done":
            if sha(f) != j["sha256"]:
                raise ValueError(f)
            continue
        if f.exists() and j["status"] == "pending":
            raise ValueError(("Unexpected previous output", f))
        print(current(), phase, num, "/", len(rows), mod, args, flush=True)
        start = time.monotonic()
        state["active"] = num
        j.update(status="running", start=current())
        sync()
        try:
            if env == "cpu":
                cpu(mod, args)
            else:
                launch(env, mod, args)
            read(f)
            j.update(
                status="done",
                sha256=sha(f),
                end=current(),
                elapsed=round(time.monotonic() - start, 1),
            )
            state["active"] = None
            sync()
        except BaseException:
            j["status"] = "interrupted"
            state["active"] = None
            sync()
            raise
    state["end"] = current()
    sync()
    print(current(), phase, len(rows), "verified outputs", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["train", "score"])
    a = p.parse_args()
    write(OUT / "protocol.json", source())
    with (OUT / "gpu.lock").open("a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.phase == "train":
            rates = min(
                (r for r in read(YOLO / "pilot.json")["trials"] if "curve" in r),
                key=lambda r: r["curve"][-1][0],
            )["lr"]
            if rates != [0.003, 0.00075]:
                raise ValueError("Pilot mismatch")
        mods = ["control", "plan", "batch"] + (
            ["neck", "joint"] if a.phase == "train" else ["stage"]
        )
        process(a.phase, study(a.phase), mods)


if __name__ == "__main__":
    main()
