"""Verify the four side runs, keeping the live worker as sole owner of queue.json."""

import argparse
import fcntl
import os
import subprocess
from copy import deepcopy
from tempfile import NamedTemporaryFile

from .protocol import ROOT, RUN, read, sha, write
from .queue import GOOD, STATE, stamp, update
from .worklist import plan

HERE = RUN / "report-recovery"
LOCK = RUN / "queue.lock"
REPORTS = {
    "report-report": "分區量化",
    "report-two_report": "2 位元",
    "report-low_report": "低位元跨資料集",
    "report-six_report": "6 MB 跨資料集",
}


def verified(state):
    rows = deepcopy(state["jobs"])
    jobs = {j.name: j for j in plan()}
    by_id = {r["id"]: r for r in rows}
    for name in REPORTS:
        row, job = by_id[name], jobs[name]
        rec = read(HERE / f"{name}.json")
        log = HERE / f"{name}.log"
        previous = row["previous_attempts"][-1] if row.get("previous_attempts") else row
        if (
            previous["status"] != "failed"
            or rec["job"] != name
            or not (rec["command"] == row["command"] == job.cmd)
            or rec["returncode"] != 0
            or not (previous["end"] <= rec["start"] <= rec["end"])
            or ROOT / rec["log"] != log
            or not log.stat().st_size
            or not job.ready()
            or not set(row["outputs"]).issubset(rec["outputs"])
            or not all(
                (ROOT / path).parent == ROOT / "docs" and sha(ROOT / path) == digest
                for path, digest in rec["outputs"].items()
            )
        ):
            raise ValueError(f"Unverified recovery for {name}")
        if previous is not row:
            if row["status"] != "done" or row["log"] != rec["log"]:
                raise ValueError(f"Unexpected later attempt for {name}")
            continue
        row["previous_attempts"] = [row.copy()]
        row.pop("error", None)
        row.update(status="done", attempt=row["attempt"] + 1)
        for field in ("log", "returncode", "start", "end"):
            row[field] = rec[field]
    return rows


def snapshot(state, rows):
    done = sum(r["status"] in GOOD for r in rows)
    bad = [r["id"] for r in rows if r["status"] in ("failed", "blocked")]
    current = state["active"] or ("等待中" if state["running"] else "已結束")
    line = (
        f"{stamp()}　{done} / {len(rows)} 項已有結果，含沿用與補跑。主佇列 {current}。"
    )
    print(line, "未解決", bad, flush=True)
    lines = [
        "# 量化佇列與 M04 補跑紀錄",
        "",
        line,
        "",
        "未解決的工作有 " + "、".join(bad) if bad else "目前沒有未解決的失敗項目。",
        "",
        "[主佇列](../STATUS.md) 執行期間保留首次失敗紀錄。結束後才合併已核對雜湊值的補跑結果。",
        "",
        "| 報表 | 第一次 | 補跑 | 產出檔案 |",
        "|---|---|---|---|",
    ]
    for name, title in REPORTS.items():
        rec = read(HERE / f"{name}.json")
        lines.append(
            f"| {title} | [失敗](../logs/{name}.log) | [成功]({name}.log) | "
            f"[{len(rec['outputs'])} 份]({name}.json) |"
        )
    with NamedTemporaryFile("w", dir=HERE, delete=False) as f:
        f.write("\n".join(lines) + "\n")
    os.replace(f.name, HERE / "STATUS.md")


def watch():
    while True:
        state = read(STATE)
        rows = verified(state)
        snapshot(state, rows)
        if state["jobs"] == rows:
            return
        result = subprocess.run(["flock", "-w", "600", str(LOCK), "true"], check=False)
        if result.returncode != 1:
            result.check_returncode()
            break
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = read(STATE)
        if final["running"] or final["started"] != state["started"]:
            raise RuntimeError(
                "Worker interrupted or replaced. Keeping original records."
            )
        rows = verified(final)
        write(HERE / "before.json", final)
        final.setdefault("directory", str(RUN.relative_to(ROOT)))
        ok = all(r["status"] in GOOD for r in rows)
        note = "批次已完成。" if ok else "仍有未完成的工作。"
        note += "4 項 M04 報表已[補跑並核對](report-recovery/STATUS.md)。"
        update(final, rows, final["gpu"], note=note, working=False)
        snapshot(final, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    if parser.parse_args().watch:
        watch()
    else:
        source = read(STATE)
        snapshot(source, verified(source))
