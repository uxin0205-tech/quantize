"""Serial review worker. Reuse completed files, check upstream identities and keep timing isolated."""

import fcntl
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from final06 import coordinate_results
from final06.protocol import ROOT, check, read, sha, write
from final06.queue import (
    GOOD,
    existing,
    perform,
    progress,
    reason,
    resources,
    stamp,
    update,
)
from final06.system_catalog import save_text, write_csv

from .plan import MAIN, OUT, STAGES, c, cq, ext, groups, light, y


def freeze(stages):
    tasks = []
    for folder, group in zip(STAGES, stages, strict=True):
        for j in group:
            tasks.append(
                [
                    len(tasks) + 1,
                    folder.name,
                    j.name,
                    "空卡" if j.quiet else "限額共用" if j.mem else "CPU",
                    j.cmd,
                    ",".join(j.after),
                ]
            )
    c.validate()
    expected = ext.manifest(ext.plan())
    expected["detectors"] = ext.compare_weights()
    if read(ext.OUT / "plan.json") != expected:
        raise ValueError("Extension plan changed")
    files = [
        c.OUT / "plan.json",
        ext.OUT / "plan.json",
        OUT / "history/before-delta/plan.json",
        *(light.STAGE / (tag + "-deployment.json") for tag in ("s16", "m04")),
        *(p / "plan.json" for p in STAGES[:-1]),
    ]
    files.extend(
        Path(__file__).with_name(k + ".py")
        for k in (
            "yolo",
            "analysis",
            "geometry",
            "tables",
            "plan",
            "queue",
            "heads",
            "light",
            "shared",
            "baseball",
            "extension_gate",
            "selected",
        )
    )
    write(
        OUT / "plan.json",
        {
            "tasks": tasks,
            "selected_tables": "delta",
            "timing_order": ["raw-delta", "delta-raw"] * 2,
            "hashes": {str(p.relative_to(ROOT)): sha(p) for p in files},
            "upstream": check(),
            "monitor_seconds": 600,
        },
    )
    write_csv(OUT / "jobs.csv", ["序號", "階段", "工作", "資源", "指令", "依賴"], tasks)


def overview():
    plans = read(OUT / "plan.json")["tasks"]
    states = {p.name: read(p / "queue.json") for p in STAGES}
    current = states[MAIN.name]
    rows = {r["id"]: r for r in current["jobs"]}
    for p in STAGES[:-1]:
        for r in states[p.name]["jobs"]:
            if rows[r["id"]]["status"] == "todo":
                rows[r["id"]] = r
    names = [a[2] for a in plans]
    groups = [
        ("YOLO 球類", names[:7]),
        ("查表、跨偵測器基準與短測", names[7:12]),
        ("人框特徵與 9 組訓練", names[12:22]),
        ("YOLO 封裝、偵測、裁切與串接", names[22:59]),
        ("MambaPose、跨偵測器與人數分層", names[59:-12]),
        ("查表與影片測速", names[-12:]),
    ]
    bad = [n for n in names if rows[n]["status"] in ("failed", "blocked")]
    live = [n for n in names if rows[n]["status"] == "running"]

    def count(ids):
        return sum(rows[n]["status"] in GOOD for n in ids)

    def line(n):
        log = rows[n].get("log")
        tail = ""
        if log and (ROOT / log).exists():
            with (ROOT / log).open("rb") as f:
                f.seek(max(0, (ROOT / log).stat().st_size - 1000))
                txt = f.read().decode(errors="replace").strip().splitlines()
                if txt:
                    tail = "　" + txt[-1][:100]
        return n + tail

    lines = [
        "# 量化研究進度",
        "",
        f"{stamp()}　已完成或沿用 {count(names)} / {len(names)} 項工作，含封裝與統計。",
        "",
        f"共用階段與主佇列的活動項目為 {'、'.join(line(n) for n in live) or '無'}。",
        current["note"],
        "",
        "| 階段 | 完成 | 合計 |",
        "|---|---:|---:|",
        *[f"| {label} | {count(ids)} | {len(ids)} |" for label, ids in groups],
        "",
        f"失敗或相依阻塞共 {len(bad)} 項。" + "、".join(bad),
        "",
        "[工作順序](jobs.csv) · [凍結配置](plan.json) · [主佇列與記錄](04-main/STATUS.md) · [前段評分](02-lut/STATUS.md) · [YOLO 訓練](03-crop/STATUS.md) · [監測紀錄](04-main/monitor.jsonl)",
        "",
        "[MambaPose 結果](../coordinates/RESULTS.md) · [補充結果](../extension/RESULTS.md) · [整體研究](../../../../research06/README.md)",
    ]
    if (y.ROOT / "RESULTS.md").exists():
        lines.append("[YOLO 配對比較](03-crop/RESULTS.md)")
    save_text(OUT / "STATUS.md", "\n".join(lines) + "\n")


def idle(job):
    return not cq.compute_pids() and not reason(job, resources(), existing())


def run():
    stages = groups()
    freeze(stages)
    jobs = [j for g in stages for j in g]
    rows = progress(jobs)
    index = {j.name: i for i, j in enumerate(jobs)}
    state = {
        "pid": os.getpid(),
        "started": stamp(),
        "directory": str(MAIN.relative_to(ROOT)),
        "poll_seconds": 90,
    }
    write(MAIN / "source.json", check())

    def report():
        light.monitor(MAIN)
        overview()
        # Write the single offline report atomically. A rendering error cannot cancel a GPU trial.
        if (ROOT / "research06/report.py").is_file():
            try:
                subprocess.run(
                    [sys.executable, "-B", "-m", "research06.report"],
                    cwd=ROOT,
                    check=True,
                    timeout=45,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(stamp(), "Report refresh failed", exc, flush=True)

    def checkpoint(note, working=True):
        update(state, rows, resources(), note=note, working=working)
        report()

    def gate(test, msg, period=30):
        due = 0
        while not test():
            update(state, rows, resources(), note=msg)
            if time.monotonic() >= due:
                report()
                due = time.monotonic() + 600
            else:
                overview()
            time.sleep(period)

    def vacant(j):
        while True:
            gate(lambda: idle(j), "等候 GPU 無其他計算程序，下一項為 " + j.name)
            time.sleep(10)
            if idle(j):
                return

    def process(job):
        i = index[job.name]
        row = rows[i]
        if job.ready():
            row.update(status="reused")
            return
        bad = [n for n in job.after if rows[index[n]]["status"] not in GOOD]
        if bad:
            row.update(status="blocked", blocked_by=bad)
            return
        if job.quiet:
            vacant(job)
        perform(job, i, state, rows, heartbeat=report)
        if (
            row["status"] == "failed"
            and job.cmd.startswith("research06.shared ")
            and (
                row.get("returncode") == 75
                or "out of memory" in row.get("error", "").lower()
            )
        ):
            clean = replace(job, cmd=job.cmd.split(" ", 2)[-1], quiet=True)
            row["shared_failure"] = row.pop("error", "allocation preflight")
            row.update(status="waiting", retry=clean.cmd)
            vacant(clean)
            perform(clean, i, state, rows, heartbeat=report)
        print(stamp(), job.name, row["status"], flush=True)
        if job.cmd.startswith("final06.coordinate") or job.name.startswith(
            ("score-cr", "pack-cr", "fit-cr")
        ):
            coordinate_results.report()
        if "final06.extension_" in job.cmd:
            ext.report()
        checkpoint(job.name + " 已檢查")

    checkpoint("核對先前結果")
    coordinate_results.report()
    # Only the short S16 exports (first measured peak 84 MiB) overlap a vector control.
    if stages[-1][36].name != "compare-roi" or stages[-1][9].name != "detect-roi1221e":
        raise ValueError("Different phase boundaries")
    for job in stages[-1][:9]:
        process(job)

    def finished():
        return not read(light.STAGE / "queue.json")["running"]

    gate(finished, "等待兩組跨偵測器基準與 MambaPose 短測。下一項為完整 COCO 串接。")
    for group in stages[:-1]:
        for j in group:
            if j.ready():
                rows[index[j.name]].update(status="reused")
    # A failed small pilot/control cannot be used to start an unverified experiment.
    for j in stages[1]:
        if not j.ready():
            process(
                replace(j, quiet=True, cmd=j.cmd.split(" ", 2)[-1])
                if j.cmd.startswith("research06.shared ")
                else j
            )
    for job in stages[-1][9:37]:
        process(job)
    for job in stages[-1][37:]:
        process(job)
    ok = all(r["status"] in GOOD for r in rows)
    checkpoint("整輪完成" if ok else "有失敗或相依阻塞，請檢查記錄", False)
    return 0 if ok else 1


if __name__ == "__main__":
    (MAIN / "logs").mkdir(parents=True, exist_ok=True)
    with (MAIN / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(run())
