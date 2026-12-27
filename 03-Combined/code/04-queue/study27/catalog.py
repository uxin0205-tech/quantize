"""Describe the finite research plan and audit the resulting receipts. Never runs GPU jobs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from final06.protocol import ROOT, read, sha, write

from . import baseball, batch, combination, outer, pose_plan, pose_queue
from .control import MAX_MB, OUT

PHASES = {
    "train": ("YOLO 融合區訓練與封裝", 30),
    "score": ("YOLO 人框、裁切與串接姿態", 45),
    "baseball": ("棒球與球棒回歸檢查", 16),
    "external": ("OCHuman 遮擋測試", 28),
    "probe": ("MambaPose 整數前向與梯度短測", 1),
    "pose-train": ("MambaPose 選學習率、訓練與封裝", 55),
    "pose-score": ("MambaPose 固定精簡版人框評分", 27),
    "combined": ("兩個模型的替換與交互作用", 13),
}
ITINERARY = OUT / "itinerary.json"


def scheduled():
    yield "train", batch.study("train")
    yield "score", batch.study("score")
    yield (
        "baseball",
        [
            ("yolo", "external", ["baseball", tag], baseball.DIR / (tag + ".json"))
            for tag in baseball.ALL
        ],
    )
    yield "external", outer.schedule()
    yield "probe", [("mambapose", "pose_fit", ["probe"], pose_plan.POSE / "probe.json")]
    yield "pose-train", pose_queue.schedule("train")
    yield "pose-score", pose_queue.schedule("score")
    yield "combined", combination.schedule()


def register():
    write(pose_plan.POSE / "intended.json", pose_plan.protocol())
    result = {}
    unique = set()
    for phase, rows in scheduled():
        title, expected = PHASES[phase]
        if len(rows) != expected:
            raise ValueError((phase, len(rows)))
        jobs = []
        for env, mod, args, path in rows:
            if path in unique:
                raise ValueError(("Repeated result", path))
            unique.add(path)
            jobs.append(
                {
                    "env": env,
                    "module": mod,
                    "args": args,
                    "result": str(path.relative_to(ROOT)),
                }
            )
        result[phase] = {"title": title, "jobs": jobs}
    write(
        ITINERARY,
        {
            "plans": {
                k: sha(ROOT / "study27" / k)
                for k in ("PROTOCOL.md", "POSE.md", "EXTERNAL.md")
            },
            "yolo": sha(OUT / "protocol.json"),
            "mamba_design": sha(pose_plan.POSE / "intended.json"),
            "external_audit": sha(outer.EXP / "audit.json"),
            "n": len(unique),
            "phases": result,
        },
    )
    write(
        OUT / "diagnostics.json",
        {
            "document": sha(ROOT / "study27/DIAGNOSTICS.md"),
            "plan": sha(ITINERARY),
            "protocol": sha(OUT / "protocol.json"),
            "fixed_seeds": pose_plan.SEEDS,
            "draws": 10000,
            "draw_seed": 1213,
        },
    )
    print("planned", len(unique), sha(ITINERARY))


def receipt(job):
    key = "-".join([job["module"], *job["args"]])
    tasks = OUT / "tasks"
    attempts = read(tasks / (key + ".json"))["attempts"]
    last = attempts[-1]
    if (
        last["job"] != key
        or last["state"] != "complete"
        or last["limit"] != MAX_MB
        or last["env"] != job["env"]
    ):
        raise ValueError(("Unverified process", key))
    raw = tasks / last["log"]
    final = json.loads(raw.read_text().strip().splitlines()[-1])
    used, reserved = (final["max_" + k + "_MiB"] for k in ("allocated", "reserved"))
    if not 0 <= used <= reserved <= MAX_MB:
        raise ValueError(("Allocator cap", key))
    return {
        "attempts": len(attempts),
        "seconds": last["elapsed"],
        "allocated_mib": used,
        "reserved_mib": reserved,
        "started": last["start"],
        "ended": last["end"],
    }


def inventory(complete=False):
    doc = read(ITINERARY)
    output = []
    for phase, plan in doc["phases"].items():
        jobs = plan["jobs"]
        state = OUT / (phase + "-queue.json")
        if phase == "probe":
            path = ROOT / jobs[0]["result"]
            done = [{"status": "done", "sha256": sha(path)}] if path.is_file() else [{}]
        elif state.exists():
            p = OUT / (phase + "-plan.json")
            lock = read(p)
            ledger = read(state)
            if (
                ledger["plan"] != sha(p)
                or lock["jobs"] != jobs
                or lock["protocol"] != doc["yolo"]
                or lock["phase"] != phase
                or any(
                    sha(Path(__file__).with_name(k + ".py")) != s
                    for k, s in lock["sources"].items()
                )
            ):
                raise ValueError(("Plan drift", phase))
            done = ledger["jobs"]
            if complete and (not ledger.get("end") or ledger.get("active")):
                raise ValueError(("Missing close", phase))
        else:
            done = [{}] * len(jobs)
        for job, task in zip(jobs, done, strict=True):
            if any(task.get(k, v) != v for k, v in job.items()):
                raise ValueError(("Unexpected job", job))
            row = {
                "id": len(output) + 1,
                "phase": phase,
                "env": job["env"],
                "task": " ".join([job["module"], *job["args"]]),
                "status": task.get("status", "planned"),
            }
            if row["status"] == "done":
                path = ROOT / job["result"]
                if sha(path) != task["sha256"]:
                    raise ValueError(("Changed evidence", path))
                row["sha256"] = task["sha256"]
                if job["env"] != "cpu":
                    row.update(receipt(job))
                else:
                    row.update(
                        seconds=task["elapsed"],
                        started=task["start"],
                        ended=task["end"],
                    )
            elif complete:
                raise ValueError(("Incomplete", job))
            output.append(row)
    if len(output) != doc["n"]:
        raise ValueError("Job count differs")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--register",
        action="store_true",
        help="Lock the full experiment list after S16 training.",
    )
    p.add_argument(
        "--final",
        action="store_true",
        help="Require complete job receipts for all phases.",
    )
    args = p.parse_args()
    if args.register:
        register()
    rows = inventory(args.final)
    print(len(rows), dict(Counter(r["status"] for r in rows)))
    for phase in PHASES:
        jobs = [r for r in rows if r["phase"] == phase]
        print(phase, len(jobs), dict(Counter(r["status"] for r in jobs)))
    if args.final:
        write(OUT / "receipts.json", rows)


if __name__ == "__main__":
    main()
