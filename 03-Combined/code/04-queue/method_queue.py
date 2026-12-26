"""A finite, restartable GPU queue for the new comparisons and the paired audit."""

import argparse
import json
import sys
import traceback

from .method_plan import LAB, PAIRS, SYSTEM, plan
from .method_results import CONTROLS, experiments, report
from .protocol import ROOT, read, sha, write
from .queue import execute, progress, stamp
from .system_catalog import write_csv


def publish():
    try:
        q = read(LAB / "queue.json")
        sample = {k: q[k] for k in ("updated", "active", "counts", "gpu", "note")}
        if q["active"]:
            log = LAB / "logs" / (q["active"] + ".log")
            if log.is_file():
                sample.update(bytes=log.stat().st_size, mtime=log.stat().st_mtime)
        with (LAB / "monitor.jsonl").open("a") as out:
            print(json.dumps(sample, ensure_ascii=False), file=out)
        report()
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        traceback.print_exc()


def stage(jobs):
    from .system_eval import lock

    if lock() != read(SYSTEM / "sources.json"):
        raise ValueError("System input fingerprints changed")
    if {k for pair in PAIRS for k in pair} - {*experiments(), *CONTROLS}:
        raise ValueError("Missing control")
    if len({p for j in jobs for p in j.outputs}) != len(jobs):
        raise ValueError("Duplicate job output")
    LAB.mkdir(parents=True, exist_ok=True)
    rows = progress(jobs)
    for j in jobs:
        if not (ROOT / (j.cmd.split()[0].replace(".", "/") + ".py")).is_file():
            raise ValueError(("Missing module", j.cmd))
        if j.name.startswith("pack-") and j.ready():
            from .method_plan import config

            f = j.outputs[0]
            meta = read(f)
            name = j.name[5:]
            if (
                meta["key"] != config(name)
                or meta["manifest"] != sha(f.parent / "runtime/SHA256SUMS")
                or meta["qms"] != sha(f.parent / "runtime/models" / (name + ".qms"))
            ):
                raise ValueError("Different existing model")
    write_csv(
        LAB / "jobs.csv",
        ["順序", "工作", "環境", "模組與參數", "相依工作", "輸出"],
        [
            [
                i,
                r["id"],
                r["model"],
                r["command"],
                ",".join(r["after"]),
                ",".join(r["outputs"]),
            ]
            for i, r in enumerate(rows, 1)
        ],
    )
    report()
    print(
        stamp(),
        len(jobs),
        "jobs",
        len(experiments()),
        "official evaluations",
        sum(j.ready() for j in jobs),
        "ready",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("stage", "run", "status"))
    a = p.parse_args()
    if a.action == "status":
        q = read(LAB / "queue.json")
        print(q["updated"], q["active"], q["counts"], q["note"])
        for row in q["jobs"]:
            if row["status"] in ("failed", "blocked"):
                print(row["id"], row.get("error", row.get("blocked_by")))
        return 0
    jobs = plan()
    stage(jobs)
    if a.action == "run":
        if (LAB / "queue.json").is_file():
            old = read(LAB / "queue.json")
            write(LAB / "history" / (old["started"].replace(":", "-") + ".json"), old)
        return execute(jobs, directory=LAB, publish=publish, heartbeat=publish)
    return 0


if __name__ == "__main__":
    sys.exit(main())
