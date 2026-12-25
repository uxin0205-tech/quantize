"""Single-user worker. Finish the prior queue and GPU handoff before the pilot."""

import argparse
import fcntl
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from .coordinate_plan import (
    ARMS,
    CONTROLS,
    OUT,
    PARENT,
    RATIO,
    SEEDS,
    SIGMAS,
    STRENGTH,
    folder,
    inputs,
    label,
    score_dir,
    sources,
    training,
)
from .coordinate_results import initial_controls, report
from .protocol import ROOT, read, write
from .queue import GOOD, execute, progress, resources, stamp, update
from .site_plan import SITE
from .system_catalog import write_csv
from .worklist import Job


def plan():
    jobs = []
    names = set()
    outputs = set()

    def add(name, task, after, mem, *paths):
        if name in names or (set(after) - names) or outputs.intersection(paths):
            raise ValueError(name)
        names.add(name)
        outputs.update(paths)
        jobs.append(
            Job("m04", name, "final06.coordinate_" + task, paths, mem, tuple(after))
        )

    add("pilot", "train pilot", [], 16500, OUT / "pilot.json")
    for seed in SEEDS:
        add(
            f"prepare-{seed}",
            f"train prepare {seed}",
            ["pilot"],
            16500,
            inputs(seed),
            inputs(seed).with_suffix(".npz"),
        )
    for stage in (list(ARMS)[:4], list(ARMS)[4:]):
        for arm in stage:
            for seed in SEEDS:
                name = label(seed, arm)
                add(
                    "fit-" + name,
                    f"train fit {seed} {arm}",
                    [f"prepare-{seed}"],
                    16500,
                    training(seed, arm),
                )
                add(
                    "pack-" + name,
                    f"train pack {seed} {arm}",
                    ["fit-" + name],
                    10500,
                    folder(seed, arm) / "model.json",
                    folder(seed, arm) / "runtime/SHA256SUMS",
                )
        if "xy" in stage:
            add(
                "w8-grid",
                "train grid",
                ["pilot"],
                8200,
                OUT / "coco/w8.json",
                OUT / "coco/w8.npz",
            )
            add(
                "compare-controls",
                "results controls",
                ["w8-grid"],
                0,
                OUT / "effects/controls.json",
            )
        for arm in stage:
            scores = []
            for seed in SEEDS:
                name = label(seed, arm)
                add(
                    "score-" + name,
                    f"train score {seed} {arm}",
                    ["pack-" + name],
                    6500,
                    score_dir(seed, arm) / "proof.json",
                )
                scores.append("score-" + name)
            if arm != "xy":
                scores.extend("score-" + label(seed, "xy") for seed in SEEDS)
            add(
                "compare-" + arm,
                "results " + arm,
                ["compare-controls", *scores],
                0,
                OUT / "effects" / (arm + ".json"),
            )
    return jobs


def stage(jobs):
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = {
        "sources": sources(),
        "predecessor": str(SITE.relative_to(ROOT)),
        "order": [[j.name, j.cmd, list(j.after)] for j in jobs],
        "parent": PARENT,
        "arms": ARMS,
        "controls": CONTROLS,
        "seeds": list(SEEDS),
        "examples": 2048,
        "epochs": 8,
        "batch": 32,
        "teacher": "W8, Q7 coordinates at detached student argmax, all 17 joints",
        "selection": "minimize unmodified vector objective on image-disjoint holdback",
        "initial_qv_gradient_ratio": RATIO,
        "strength_overrides": STRENGTH,
        "huber_beta_px": 2,
        "selection_coefficient_dual": 0.2,
        "sigmas": SIGMAS,
        "primary": "each of 8 arms minus vector, same seed, fixed image draws",
        "paired_image_draws": 10000,
        "resampling_seed": 1213,
        "interval": 1 - 0.05 / len(ARMS),
        "secondary": "minus decoded and minus xy, exploratory",
        "detector": "compact",
        "joint_group": 4,
        "box_threshold": 0.25,
        "batch_inference": 1,
        "total_crops": 10750,
        "images": 5000,
        "monitor_seconds": 600,
    }
    write(OUT / "plan.json", manifest)
    initial_controls()
    write_csv(
        OUT / "jobs.csv",
        ["順序", "工作", "命令", "相依工作", "最低可用顯存 MiB", "輸出"],
        [
            [
                i,
                j.name,
                j.cmd,
                ",".join(j.after),
                j.mem,
                ",".join(str(p.relative_to(ROOT)) for p in j.outputs),
            ]
            for i, j in enumerate(jobs, 1)
        ],
    )
    report()
    print(stamp(), len(jobs), "jobs, 24 fits, 24 compact B1 evaluations", flush=True)


def snapshot():
    state = read(OUT / "queue.json")
    fields = {k: state[k] for k in ("updated", "active", "counts", "gpu", "note")}
    log = OUT / "logs" / (str(state["active"]) + ".log")
    if log.exists():
        fields.update(log_bytes=log.stat().st_size, log_time=log.stat().st_mtime)
    with (OUT / "monitor.jsonl").open("a") as f:
        print(json.dumps(fields, ensure_ascii=False), file=f)
    try:
        report()
    except (OSError, ValueError, KeyError, ArithmeticError, TypeError):
        traceback.print_exc()


def compute_pids():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return [int(s) for s in output.splitlines() if s.strip()]


def start_time(pid):
    if pid is None:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def handoff(jobs, share, pid):
    if share and pid:
        raise ValueError("Conflicting scheduling settings")
    key = start_time(pid)
    state = {
        "pid": os.getpid(),
        "directory": str(OUT.relative_to(ROOT)),
        "started": stamp(),
        "poll_seconds": 60,
        "share": share,
        "after_pid": pid,
        "after_start": key,
    }
    rows = progress(jobs)
    now = time.monotonic()
    due, idle = now, None
    with (SITE / "queue.lock").open("rb") as lock:
        while True:
            prior = read(SITE / "queue.json")
            gpu = resources()
            busy = [] if share else compute_pids()
            parent = key is not None and start_time(pid) == key
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError:
                locked = False
            previous = sum(j["status"] in GOOD for j in prior["jobs"])
            ready = locked and not prior["running"] and previous == len(prior["jobs"])
            if not ready and locked:
                fcntl.flock(lock, fcntl.LOCK_UN)
            now = time.monotonic()
            if not ready or parent or busy:
                idle = None
            elif idle is None:
                idle = now
            if idle is not None and (share or now - idle >= 60):
                break
            why = (
                "等候原量化佇列結束"
                if not ready
                else "等候既有 GPU 工作及其排程程序結束"
                if parent or busy
                else "確認 GPU 連續 60 秒無計算工作"
            )
            note = f"原量化佇列 {previous} / {len(prior['jobs'])}，{why}。新批次尚未使用 GPU。"
            state["compute_pids"] = busy
            update(state, rows, gpu, note=note)
            if now >= due:
                snapshot()
                print(stamp(), note, flush=True)
                due = now + 600
            time.sleep(min(60, max(0.1, due - time.monotonic())))
        print(stamp(), "GPU handoff complete", flush=True)
        write(
            OUT / "handoff.json",
            {
                "at": stamp(),
                "share": share,
                "after_pid": pid,
                "prior_completed": previous,
                "gpu": gpu,
            },
            mutable=True,
        )
        return execute(jobs, directory=OUT, publish=snapshot, heartbeat=snapshot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "status", "run", "report"))
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--after-pid", type=int)
    args = parser.parse_args()
    if args.action == "status":
        q = read(OUT / "queue.json")
        print(q["updated"], q["counts"], q["note"])
        for item in q["jobs"]:
            if item["status"] == "failed":
                print(item["id"], item["error"])
        return
    if args.action == "report":
        return report()
    jobs = plan()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "service.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage(jobs)
        if args.action == "run":
            return handoff(jobs, args.share, args.after_pid)


if __name__ == "__main__":
    raise SystemExit(main())
