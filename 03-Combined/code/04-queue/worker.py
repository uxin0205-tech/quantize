"""One finite, foreground worker for the user service. No commands from manifests."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .protocol import ENV, ROOT, RUN, check, read, write
from .worklist import plan

STATE = RUN / "queue.json"
POLL = 90
GOOD = ("done", "reused")
WORDS = {
    "todo": "等待",
    "running": "執行中",
    "done": "完成",
    "reused": "沿用",
    "blocked": "前項失敗",
    "failed": "失敗",
    "waiting": "等候資源",
}
GPU = [
    "nvidia-smi",
    "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.free",
    "--format=csv,noheader,nounits",
    "-i",
    "0",
]


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def resources():
    data = subprocess.check_output(GPU, text=True, timeout=15).strip().split(", ")
    name, temperature, load, used, free = data
    return {
        "name": name,
        "temperature_C": int(temperature),
        "load_pct": int(load),
        "used_MiB": int(used),
        "free_MiB": int(free),
        "disk_GiB": shutil.disk_usage(ROOT).free // 2**30,
    }


def existing():
    """Do not launch the same experiment as an external worker or its data workers."""
    commands = set()
    for proc in Path("/proc").glob("[0-9]*"):
        if proc.name == str(os.getpid()):
            continue
        try:
            if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != ROOT:
                continue
            args = (
                (proc / "cmdline")
                .read_bytes()
                .decode(errors="replace")
                .strip("\0")
                .split("\0")
            )
        except OSError:
            continue
        if len(args) > 2 and Path(args[0]).name.startswith("python"):
            if "-m" in args:
                cmd = " ".join(args[args.index("-m") + 1 :])
            else:
                cmd = " ".join(a for a in args[1:] if a != "-B")
            if cmd.startswith(("adaptive.", "final06.", "release_adaptive/", "runs/")):
                commands.add(cmd)
    return sorted(commands)


def reason(job, gpu, others):
    if any(
        v == job.cmd
        or (
            job.cmd.startswith("adaptive.stream_coco run ")
            and v.startswith("adaptive.stream_coco run ")
        )
        for v in others
    ):
        return "已有相同類型的評估執行中"
    if job.quiet and (others or gpu["used_MiB"] > 2600 or gpu["load_pct"] > 15):
        return "等候獨占測速"
    if job.mem > gpu["free_MiB"]:
        return f"需要 {job.mem} MiB 可用顯存"
    if gpu["disk_GiB"] < 8:
        return "磁碟剩餘空間不足 8 GiB"
    if job.mem and gpu["temperature_C"] >= 85:
        return "等候 GPU 降溫"
    return ""


def progress(jobs):
    return [
        {
            "id": j.name,
            "model": j.tag,
            "command": j.cmd,
            "after": list(j.after),
            "outputs": [str(p.relative_to(ROOT)) for p in j.outputs],
            "minimum_free_MiB": j.mem,
            "isolate": j.quiet,
            "status": "reused" if j.ready() else "todo",
        }
        for j in jobs
    ]


def update(state, rows, gpu, active=None, note="", *, working=True):
    counts = dict(Counter(r["status"] for r in rows))
    current = rows[active] if active is not None else None
    state.update(
        updated=stamp(),
        counts=counts,
        jobs=rows,
        gpu=gpu,
        active=current["id"] if current else None,
        note=note,
        running=working,
    )
    directory = ROOT / state["directory"]
    write(directory / "queue.json", state, mutable=True)
    complete = sum(counts.get(s, 0) for s in GOOD)
    lines = [
        "# 第 06 組量化工作進度",
        "",
        f"台北時間 {state['updated']}。{complete} / {len(rows)} 項已有結果，含沿用的驗證與包裝。",
        "",
        f"{gpu['name']}，{gpu['temperature_C']} °C，使用率 {gpu['load_pct']}%，剩餘 {gpu['free_MiB']} MiB 顯存。",
        "",
        note,
        "",
        "| 工作 | 模型 | 狀態 | 記錄 |",
        "|---|---|---|---|",
    ]
    for r in rows:
        log = "—"
        if r.get("log"):
            path = (ROOT / r["log"]).relative_to(directory)
            log = f"[{r['id']}]({path})"
            if r.get("previous_attempts"):
                log += f" · [首次](logs/{r['id']}.log)"
        lines.append(
            f"| {r['id']} | {r['model'].upper()} | {WORDS[r['status']]} | {log} |"
        )
    lines.extend(
        [
            "",
            "狀態、執行參數與檔案清單見 [queue.json](queue.json)。長工作每 90 秒更新。",
        ]
    )
    with NamedTemporaryFile("w", dir=directory, delete=False) as f:
        f.write("\n".join(lines) + "\n")
    os.replace(f.name, directory / "STATUS.md")


def tail(path):
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 4096))
        return f.read().decode(errors="replace")


def command(job):
    script, *args = job.cmd.split()
    if script.endswith(".py"):
        file = ROOT / script
        if not file.resolve().is_relative_to(ROOT) or not file.is_file():
            raise ValueError(f"Missing script {file}")
        entry = [str(file)]
    else:
        entry = ["-m", script]
    return [str(ROOT.parent / ENV[job.tag] / ".venv/bin/python"), "-B", *entry, *args]


def perform(job, i, state, rows, *, heartbeat=None):
    row = rows[i]
    directory = ROOT / state["directory"]
    logfile = directory / "logs" / (job.name + ".log")
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "YOLO_CONFIG_DIR": str(directory / "ultralytics"),
        "MPLCONFIGDIR": str(directory / "mpl"),
    }
    # The standalone integer verifier checks this before it loads the packed model.
    if job.cmd.startswith("final06.site_train pack "):
        env["DISABLE_PTXAS_OPT"] = "1"
    for attempt in range(2):
        while True:
            gpu = resources()
            others = existing()
            if job.ready():
                row.update(status="reused", end=stamp())
                return
            why = reason(job, gpu, others)
            if not why and (
                not attempt or gpu["free_MiB"] >= min(27000, job.mem + 5000)
            ):
                break
            if job.cmd in others:
                row.update(status="running", external=True)
                if logfile.is_file():
                    row["log"] = str(logfile.relative_to(ROOT))
                why = "由現有程序執行，完成後自動接續下一項"
            else:
                row.update(status="waiting")
            update(
                state, rows, gpu, i, job.name + "　" + (why or "等其他工作釋放更多顯存")
            )
            time.sleep(35)
        argv = command(job)
        row.update(
            status="running",
            start=stamp(),
            log=str(logfile.relative_to(ROOT)),
            attempt=attempt + 1,
        )
        print(row["start"], job.name, job.cmd, flush=True)
        with logfile.open("ab") as output:
            output.write(("\n" + stamp() + "  " + " ".join(argv) + "\n").encode())
            output.flush()
            with subprocess.Popen(
                argv,
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                cwd=ROOT,
            ) as p:
                row["pid"] = p.pid
                next_report = time.monotonic() + 600
                if heartbeat:
                    update(state, rows, gpu, i, "正在執行 " + job.name)
                    heartbeat()
                while True:
                    update(state, rows, gpu, i, "正在執行 " + job.name)
                    try:
                        seconds = (
                            min(POLL, max(0.1, next_report - time.monotonic()))
                            if heartbeat
                            else POLL
                        )
                        code = p.wait(timeout=seconds)
                        break
                    except subprocess.TimeoutExpired:
                        gpu = resources()
                        if heartbeat and time.monotonic() >= next_report:
                            update(state, rows, gpu, i, "正在執行 " + job.name)
                            heartbeat()
                            next_report = time.monotonic() + 600
        row.update(end=stamp(), returncode=code)
        row.pop("pid", None)
        if code == 0 and (not job.outputs or job.ready()):
            row["status"] = "done"
            return
        error = tail(logfile)
        if attempt or "out of memory" not in error.lower():
            row["error"] = "Missing results" if not code else error[-1400:]
            row["status"] = "failed"
            return


def execute(jobs, *, directory=RUN, publish=None, heartbeat=None):
    (directory / "logs").mkdir(exist_ok=True, parents=True)
    with (directory / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A queue worker is already active")
        write(directory / "source.json", check())
        rows = progress(jobs)
        byid = {r["id"]: r for r in rows}
        state = {
            "pid": os.getpid(),
            "started": stamp(),
            "poll_seconds": POLL,
            "directory": str(directory.relative_to(ROOT)),
        }
        update(state, rows, resources(), note="開始依清單執行")
        for i, job in enumerate(jobs):
            row = rows[i]
            if row["status"] in GOOD:
                continue
            bad = [k for k in job.after if byid[k]["status"] not in GOOD]
            if bad:
                row.update(status="blocked", blocked_by=bad)
                continue
            try:
                perform(job, i, state, rows, heartbeat=heartbeat)
            except (ValueError, OSError, subprocess.SubprocessError) as e:
                row.update(status="failed", error=str(e), end=stamp())
            print(stamp(), job.name, row["status"], flush=True)
            update(state, rows, resources())
            if publish:
                publish()
        ok = all(r["status"] in GOOD for r in rows)
        update(
            state,
            rows,
            resources(),
            note="批次已完成" if ok else "部分工作失敗，請檢查記錄",
            working=False,
        )
        if publish:
            publish()
        return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "plan", "status"))
    a = p.parse_args()
    if a.action == "status":
        state = read(STATE)
        print(
            state["updated"],
            state["active"],
            state["note"],
            state["counts"],
            state["gpu"],
        )
        for r in state["jobs"]:
            if r["status"] in ("failed", "blocked"):
                print(r["id"], r.get("error", r.get("blocked_by")))
        return 0
    jobs = plan()
    if a.action == "plan":
        print(json.dumps(progress(jobs), ensure_ascii=False, indent=2))
        return 0
    if Path.cwd() != ROOT:
        raise SystemExit("Run at project root")
    return execute(jobs)


if __name__ == "__main__":
    sys.exit(main())
