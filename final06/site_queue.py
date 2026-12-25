"""Queue one finite 3-bit experiment after the running 06 ablation worker."""

import argparse
import fcntl
import json
import os
import time
import traceback

from .protocol import ROOT, read, write
from .queue import execute, progress, resources, stamp, update
from .site_plan import (
    ARMS,
    NEW,
    PARENT,
    PREVIOUS,
    SCORE,
    SEEDS,
    SITE,
    folder,
    label,
    score_dir,
    sources,
    training,
)
from .site_results import report
from .system_catalog import write_csv
from .worklist import Job


def plan():
    jobs = []

    def add(name, cmd, output, mem, after=()):
        jobs.append(Job("m04", name, "final06." + cmd, (output,), mem, tuple(after)))

    for split in ("dev", "confirmation", "coco"):
        add(
            "cross-" + split,
            "site_diagnose " + split,
            SITE / "diagnostics" / (split + ".json"),
            8200,
        )
    add(
        "effects-cross",
        "site_results diagnostics",
        SITE / "diagnostic_effects.json",
        0,
        ["cross-coco"],
    )
    for seed, arm in NEW:
        name = label(seed, arm)
        add("fit-" + name, f"site_train fit {seed} {arm}", training(seed, arm), 16500)
        add(
            "pack-" + name,
            f"site_train pack {seed} {arm}",
            folder(seed, arm) / "model.json",
            10500,
            ["fit-" + name],
        )
    for seed, arm in SCORE:
        name = label(seed, arm)
        add(
            "score-" + name,
            f"site_train score {seed} {arm}",
            score_dir(seed, arm) / "proof.json",
            6500,
            ["pack-" + name] if (seed, arm) in NEW else (),
        )
    add(
        "effects-qat",
        "site_results compare",
        SITE / "effects.json",
        0,
        ["score-" + label(s, a) for s, a in SCORE],
    )
    return jobs


def stage(jobs):
    SITE.mkdir(parents=True, exist_ok=True)
    names = set()
    paths = set()
    for j in jobs:
        if j.name in names or j.outputs[0] in paths or set(j.after) - names:
            raise ValueError(j.name)
        names.add(j.name)
        paths.add(j.outputs[0])
    manifest = {
        "sources": sources(),
        "order": [[j.name, j.cmd, list(j.after)] for j in jobs],
        "parent": PARENT,
        "teacher": "w8",
        "seed": list(SEEDS),
        "modes": ARMS,
        "fit_crops": 2048,
        "epochs": 8,
        "batch": 32,
        "lambda": 0.2,
        "comparison": "decoded minus each of vector, plain, spatial, permuted",
        "trigger": "Only recommend trying 4 bits if both the vector and spatial 98.75% lower bounds exceed zero",
        "paired_image_draws": 10000,
        "seed_resample": 1213,
        "four_primary_intervals": 0.9875,
        "diagnostic_draws": 1000,
        "detector": "compact",
        "box_threshold": 0.25,
        "total_crops": 10750,
    }
    write(SITE / "plan.json", manifest)
    write_csv(
        SITE / "jobs.csv",
        ["順序", "工作", "命令", "相依工作", "最低可用顯存 MiB", "輸出"],
        [
            [
                i,
                j.name,
                j.cmd,
                ",".join(j.after),
                j.mem,
                str(j.outputs[0].relative_to(ROOT)),
            ]
            for i, j in enumerate(jobs, 1)
        ],
    )
    print(
        stamp(),
        len(jobs),
        "steps",
        len(NEW),
        "new fits",
        len(SCORE),
        "B1 evaluations",
        flush=True,
    )


def snapshot():
    state = read(SITE / "queue.json")
    fields = {k: state[k] for k in ("updated", "active", "counts", "gpu", "note")}
    p = SITE / "logs" / (str(state["active"]) + ".log")
    if p.is_file():
        fields.update(log_bytes=p.stat().st_size, log_time=p.stat().st_mtime)
    with (SITE / "monitor.jsonl").open("a") as out:
        print(json.dumps(fields, ensure_ascii=False), file=out)
    report()


def publish():
    try:
        snapshot()
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError):
        traceback.print_exc()


def after_ablation(jobs):
    state = {
        "directory": str(SITE.relative_to(ROOT)),
        "pid": os.getpid(),
        "started": stamp(),
        "poll_seconds": 90,
    }
    rows = progress(jobs)
    # A kernel lock, held by the other worker through completion, protects the handoff.
    with (PREVIOUS / "queue.lock").open("rb") as previous:
        due = 0
        while True:
            try:
                fcntl.flock(previous, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                pass
            prior = read(PREVIOUS / "queue.json")
            total = sum(prior["counts"].get(k, 0) for k in ("done", "reused"))
            note = f"已排隊，等待前一輪釋放 GPU。前一輪已完成 {total} / {len(prior['jobs'])} 項，目前為 {prior['active'] or '工作交接'}。"
            update(state, rows, resources(), note=note)
            if time.monotonic() >= due:
                snapshot()
                print(stamp(), note, flush=True)
                due = time.monotonic() + 600
            time.sleep(min(90, max(0.1, due - time.monotonic())))
        if read(SITE / "plan.json")["sources"] != sources():
            raise ValueError("Changed inputs during wait")
        print(stamp(), "Previous worker released the device", flush=True)
        return execute(jobs, directory=SITE, publish=publish, heartbeat=publish)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("stage", "run", "report", "status"))
    a = p.parse_args()
    if a.action == "status":
        q = read(SITE / "queue.json")
        print(q["updated"], q["counts"], q["note"])
        for row in q["jobs"]:
            if row["status"] in ("failed", "blocked"):
                print(row["id"], row.get("error", row.get("blocked_by")))
        return
    if a.action == "report":
        return report()
    jobs = plan()
    stage(jobs)
    if a.action == "stage":
        return report()
    with (SITE / "service.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Site worker already active")
        return after_ablation(jobs)


if __name__ == "__main__":
    raise SystemExit(main())
