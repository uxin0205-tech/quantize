"""One foreground batch. No scheduler. Stops on errors and limits only its own children."""

import argparse
import fcntl
import os
import signal
import subprocess
import time
from datetime import datetime
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

from final06.protocol import ROOT, RUN, read, sha, write

ZONE = ZoneInfo("Asia/Taipei")
END = datetime(2026, 12, 27, 7, 13, tzinfo=ZONE)
REVIEW = RUN / "thesis/review"
MAIN = REVIEW / "04-main"
OUT = REVIEW / "followup"
DEFAULT = "mambapose"
DETECT = "yolo"


def stamp():
    return datetime.now(ZONE).isoformat(timespec="seconds")


def jobs():
    delta = REVIEW / "delta-coco"
    for stage, receipt, minimum in (
        ("detect", "detections/balanced/proof.json", 1940),
        ("crops", "crops/balanced/proof.json", 35),
        ("pose", "scores/balanced-w6467/proof.json", 850),
        ("verify", "verified.json", 8),
    ):
        yield (
            f"delta-{stage}",
            DETECT if stage == "detect" else DEFAULT,
            ["-m", "research06.delta_eval", stage],
            delta / receipt,
            minimum,
        )
    plan = read(REVIEW / "cross/plan.json")
    labels = [f"{s}-{a}-{b}" for s, (a, b) in product(plan["seeds"], plan["cells"])]
    for label, name in zip(labels, plan["profiles"], strict=True):
        yield (
            label,
            DEFAULT,
            ["-m", "research06.cross", label],
            RUN / "system/scores" / name / "proof.json",
            815,
        )
    yield (
        "cross-compare",
        DEFAULT,
        ["-m", "research06.cross", "compare"],
        REVIEW / "cross/effects.json",
        145,
    )
    for op, receipt, minimum in (
        ("capture", "features.json", 1160),
        ("project", "boxes.json", 25),
        ("compare", "effects.json", 250),
    ):
        yield (
            f"heads-{op}",
            DEFAULT if op == "compare" else DETECT,
            ["projection_study.py", op],
            REVIEW / "projection" / receipt,
            minimum,
        )


def specs():
    steps = list(jobs())
    if len(steps) != 20 or len({v[0] for v in steps}) != 20:
        raise ValueError("Unexpected follow-up size")
    return {
        "last_child": END.isoformat(),
        "locked": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                Path(__file__).resolve(),
                ROOT / "projection_study.py",
                ROOT / "research06/delta_eval.py",
                ROOT / "research06/cross.py",
                REVIEW / "plan.json",
                REVIEW / "delta-coco/plan.json",
                REVIEW / "cross/plan.json",
                REVIEW / "projection/trained.json",
            )
        },
        "jobs": [
            {
                "id": k,
                "interpreter": v,
                "args": a,
                "output": str(p.relative_to(ROOT)),
                "min_seconds": t,
            }
            for k, v, a, p, t in steps
        ],
    }


def publish(state, current, phase):
    state.update(updated=stamp(), active=current, state=phase)
    write(OUT / "queue.json", state, mutable=True)


def run():
    plan = read(OUT / "plan.json")
    if plan != specs() or Path.cwd() != ROOT:
        raise ValueError("Changed follow-up plan or wrong cwd")
    q = read(MAIN / "queue.json")
    if (
        q["running"]
        or len(q["jobs"]) != 164
        or read(MAIN / "handoff.json")["state"] != "finished"
        or any(j["status"] not in ("done", "reused") for j in q["jobs"])
    ):
        raise RuntimeError("Original experiments have priority")
    state = {
        "started": stamp(),
        "plan": sha(OUT / "plan.json"),
        "main": sha(MAIN / "queue.json"),
        "jobs": [dict(j, status="pending") for j in plan["jobs"]],
    }
    for item in state["jobs"]:
        tag, args, proof = item["id"], item["args"], ROOT / item["output"]
        left = END.timestamp() - time.time()
        if left < 2 or (not proof.is_file() and left < item["min_seconds"]):
            item.update(status="deferred", reason="time budget")
            publish(state, None, "deadline")
            print(stamp(), "Time limit before", tag, flush=True)
            return
        # Avoid starting a partial factorial when already too late to measure all four cells.
        if tag == "1221-equal-vector":
            missing = sum(
                not (ROOT / j["output"]).is_file() for j in state["jobs"][4:16]
            )
            if left < 775 * missing + 145:
                item.update(
                    status="deferred", reason="insufficient time for full factorial"
                )
                publish(state, None, "deadline")
                return
        env = dict(
            os.environ,
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="2",
            DISABLE_PTXAS_OPT="1",
            PYTHONUNBUFFERED="1",
            MPLCONFIGDIR=str(OUT / "mpl"),
            YOLO_CONFIG_DIR=str(OUT / "yolo"),
        )
        if tag in (
            "delta-crops",
            "delta-verify",
            "cross-compare",
            "heads-compare",
            "heads-project",
        ):
            env["CUDA_VISIBLE_DEVICES"] = ""
        exe = ROOT.parent / item["interpreter"] / ".venv/bin/python"
        start = time.monotonic()
        item.update(status="running", start=stamp())
        publish(state, tag, "running")
        print(stamp(), "Start", tag, flush=True)
        with (OUT / (tag + ".log")).open("a") as log:
            print(stamp(), *args, file=log, flush=True)
            proc = subprocess.Popen(
                [str(exe), "-B", *args],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                result = proc.wait(timeout=max(0, END.timestamp() - time.time()))
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                item.update(status="stopped", end=stamp())
                publish(state, None, "stopped")
                raise
        item.update(
            end=stamp(), elapsed=round(time.monotonic() - start, 2), exit_code=result
        )
        if result or not proof.is_file():
            item["status"] = "failed"
            publish(state, None, "failed")
            raise RuntimeError(tag + " failed. See " + str(OUT / (tag + ".log")))
        item.update(status="done", sha256=sha(proof))
        publish(state, None, "running")
        print(stamp(), "Verified", tag, item["elapsed"], flush=True)
    publish(state, None, "finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "run"))
    action = parser.parse_args().action
    if action == "plan":
        write(OUT / "plan.json", specs())
        print(sha(OUT / "plan.json"))
    else:
        with (OUT / "batch.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run()
