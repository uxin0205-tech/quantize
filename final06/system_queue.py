"""A serialized 06 B1 queue. Keep the larger fixed-box study in its own ledger."""

import argparse
import csv
import fcntl
import subprocess
import sys

from .protocol import ROOT, RUN, read, write
from .queue import execute, progress, update
from .system_plan import HERE, plan


def manifest(jobs):
    HERE.mkdir(parents=True, exist_ok=True)
    rows = progress(jobs)
    with (HERE / "jobs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["順序", "工作", "模型", "模組與參數", "相依工作", "輸出"])
        for i, r in enumerate(rows, 1):
            writer.writerow(
                [
                    i,
                    r["id"],
                    r["model"],
                    r["command"],
                    ",".join(r["after"]),
                    ",".join(r["outputs"]),
                ]
            )
    return rows


def publish():
    # A report error should not interrupt a GPU run. The CLI can be rerun alone.
    report = ROOT / "final06/system_report.py"
    if report.is_file():
        code = subprocess.run(
            [sys.executable, "-B", "-m", "final06.system_report"], check=False
        ).returncode
        if code:
            print("Report update failed", code, flush=True)


def run(action):
    jobs = plan()
    if action == "status":
        q = read(HERE / "queue.json")
        print(q["updated"], q["counts"], q["active"], q["note"])
        for r in q["jobs"]:
            if r["status"] in ("failed", "blocked"):
                print(r["id"], str(r.get("error", r.get("blocked_by")))[-210:])
        return 0
    if action == "stage":
        HERE.mkdir(exist_ok=True, parents=True)
        with (HERE / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (HERE / "queue.json").exists():
                raise FileExistsError("Use run to resume the existing queue")
            state = {"directory": str(HERE.relative_to(ROOT))}
            items = manifest(jobs)
            gpu = read(RUN / "queue.json")["gpu"]
            update(
                state,
                items,
                gpu,
                note="已排程。等待第 06 組封裝與影片工作釋放 GPU，讀值沿用主佇列。",
                working=False,
            )
        return 0
    from .system_eval import lock

    if lock() != read(HERE / "sources.json"):
        raise ValueError("The 06 inputs changed before launch")
    if (HERE / "queue.json").exists():
        old = read(HERE / "queue.json")
        if old.get("started"):
            write(HERE / "history" / (old["started"].replace(":", "-") + ".json"), old)
    manifest(jobs)
    return execute(jobs, directory=HERE, publish=publish, heartbeat=publish)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("stage", "run", "status"))
    sys.exit(run(p.parse_args().action))
