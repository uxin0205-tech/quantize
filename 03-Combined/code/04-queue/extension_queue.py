"""Finish the existing coordinate study before starting the independent validation queue."""

import argparse
import fcntl
import json
import os
import time
from statistics import median

from . import coordinate_plan as coord
from . import extension_stream as video
from .coordinate_queue import compute_pids
from .extension_ball import BASELINE, NAMES, OUT, TABLE, compare_weights
from .extension_pose import TRANSFER, proof
from .protocol import ROOT, RUN, SYSTEM, read, sha, write
from .queue import GOOD, execute, progress, resources, stamp, update
from .system_catalog import rows, save_text, write_csv
from .system_eval import HERE
from .worklist import Job


def plan():
    jobs = []
    ids = set()
    paths = set()

    def add(tag, task, outputs, mem=0, after=()):
        key = task.replace(" ", "-")
        if key in ids or set(after) - ids or paths.intersection(outputs):
            raise ValueError("Invalid dependencies or duplicate output for " + key)
        ids.add(key)
        paths.update(outputs)
        jobs.append(
            Job(
                tag,
                key,
                "final06.extension_" + task,
                tuple(outputs),
                mem,
                tuple(after),
                bool(mem),
            )
        )
        return key

    scores = []
    for arm in TRANSFER:
        for seed in coord.SEEDS:
            if (seed, arm) == (1221, "vector"):
                continue
            model = coord.label(seed, arm)
            scores.append(
                add(
                    "m04",
                    f"pose score {seed} {arm}",
                    [HERE / "scores" / ("balanced-" + model) / "proof.json"],
                    6500,
                )
            )
    add(
        "system",
        "pose compare",
        [OUT / "transfer.json", OUT / "transfer.csv", OUT / "transfer-scores.csv"],
        after=scores,
    )
    add(
        "system",
        "pose crowds",
        [OUT / "crowds.csv", OUT / "crowds-effects.csv"],
        after=scores,
    )
    ball = []
    for n in NAMES:
        ball.append(
            add("s16", "ball " + n, [OUT / "baseball" / (n + ".json")], 10500, ball[:1])
        )
    add(
        "system",
        "ball merge",
        [OUT / "baseball.json", OUT / "system-baseball.csv"],
        after=ball,
    )
    timing = [
        add("system", f"stream run {name} {i}", [video.OUT / f"{name}-{i}.json"], 9500)
        for name, i in video.ORDER
    ]
    add("system", "stream summary", [video.OUT / "timing.csv"], after=timing)
    return jobs


def manifest(jobs):
    coord.validate()
    proof("balanced", 1221, "vector")
    files = [
        coord.OUT / "plan.json",
        TABLE,
        BASELINE,
        OUT / "prior.csv",
        OUT / "prior-effects.csv",
        HERE / "sources.json",
        HERE / "scores/balanced-vector/proof.json",
        HERE / "crops/balanced/proof.json",
        RUN / "thesis/ablation/video.json",
        SYSTEM / "roi_stream.py",
        SYSTEM / "yolo_part/p5_joint/metrics.py",
        SYSTEM / "yolo_part/p5_pose/screen.py",
        ROOT / "score_integer.py",
        ROOT / "s16_integer.py",
        *[
            ROOT / "final06" / (k + ".py")
            for k in (
                "extension_pose",
                "extension_ball",
                "extension_queue",
                "extension_stream",
                "system_pose",
                "system_stats",
                "ablation_analysis",
                "anchored_table",
                "run_video",
            )
        ],
    ]
    return {
        "sha256": {str(p.relative_to(ROOT.parent)): sha(p) for p in files},
        "after": sha(coord.OUT / "plan.json"),
        "jobs": [[x.name, x.cmd, list(x.after)] for x in jobs],
        "primary": "balanced xy and oks minus vector, fixed three seeds, 97.5% paired intervals each",
        "secondary": "detector interaction, crowd diagnostics, unthresholded baseball ranking, video timing",
        "seeds": list(coord.SEEDS),
        "draws": 10000,
        "resampling_seed": 1213,
        "frame_warmup": video.WARM,
        "monitor_seconds": 600,
    }


def stage(jobs):
    data = manifest(jobs)
    data["detectors"] = compare_weights()
    write(OUT / "plan.json", data)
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


def report():
    lines = [
        "# 第 06 組補充驗證",
        " [狀態](STATUS.md) · [工作清單](jobs.csv) · [事前計畫](plan.json) · [前序座標 QAT](../coordinates/RESULTS.md)",
        "## 跨偵測器驗證",
        "固定 M04 同一份權重，逐種子相減後平均。平衡版兩個主比較各用 97.5% 區間，另列精簡版與交互作用作探索。",
    ]
    if (OUT / "transfer.json").exists():
        lines.append(
            "| 方法 | YOLO | AP 差 | 配對區間 |\n|---|---|---:|---|\n"
            + "\n".join(
                f"| {a} | {d} | {avg:+.3f} | {pct:g}% [{lo:+.3f}, {hi:+.3f}] |"
                for a, d, _, _, _, avg, pct, lo, hi in read(OUT / "transfer.json")[
                    "comparisons"
                ]
            )
        )
        lines.append("[逐組評分](transfer-scores.csv) · [種子差異](transfer.csv)")
    else:
        lines.append("等待前序訓練與平衡版評分。")
    lines.extend(
        [
            "## 人數分層",
            "[前輪三種子資料](prior.csv) · [前輪距離加權減向量基準](prior-effects.csv)",
        ]
    )
    if (OUT / "crowds-effects.csv").exists():
        lines.append("[全部逐組資料](crowds.csv) · [相對向量基準](crowds-effects.csv)")
    lines.append("## YOLO 球類評分")
    balls = []
    for n in NAMES:
        path = OUT / "baseball" / (n + ".json")
        if path.exists():
            b = read(path)
            balls.append(
                f"| {n} | {100 * b['bbat']['ball_ap']['AP50_95']:.3f} | {100 * b['bbat']['bat_ap']['AP50_95']:.3f} | {100 * b['mlb']['ball']['f1']:.3f} |"
            )
    lines.append(
        "| YOLO | 球 AP | 球棒 AP | MLB 球 F1 |\n|---|---:|---:|---:|\n"
        + "\n".join(balls)
        if balls
        else "尚無補測結果。"
    )
    if (OUT / "baseball.json").exists():
        lines.append(
            "[補齊 8 筆的系統表](system-baseball.csv) · [與精簡版逐筆輸出是否一致](baseball.json)"
        )
    lines.append("## 影片測速")
    if (video.OUT / "timing.csv").exists():
        records = list(rows(video.OUT / "timing.csv"))
        summaries = []
        for name in video.CASES:
            full = [r for r in records if r["系統"] == name and r["原版人數"] == "all"]
            stats = [
                median(float(r[k]) for r in full) for k in ("P50 ms", "P95 ms", "FPS")
            ]
            peak = max(int(r["雙程序顯存取樣峰值 MiB"]) for r in full)
            summaries.append(
                f"| {name} | {stats[0]:.2f} | {stats[1]:.2f} | {stats[2]:.2f} | {peak} |"
            )
        lines.append(
            "前三欄取三輪中位數，顯存為三次最高取樣值。[分輪與人數分組](stream/timing.csv)"
        )
        lines.append(
            "| 系統 | P50 ms | P95 ms | FPS | 取樣峰值 MiB |\n|---|---:|---:|---:|---:|\n"
            + "\n".join(summaries)
        )
    else:
        lines.append("待完成三輪測速。原片沒有單人畫面。")
    save_text(OUT / "RESULTS.md", "\n\n".join(lines) + "\n")


def monitor():
    state = read(OUT / "queue.json")
    record = {k: state[k] for k in ("updated", "active", "counts", "gpu", "note")}
    if state["active"]:
        log = OUT / "logs" / (state["active"] + ".log")
        if log.exists():
            record.update(log_bytes=log.stat().st_size, log_time=log.stat().st_mtime)
    with (OUT / "monitor.jsonl").open("a") as f:
        print(json.dumps(record, ensure_ascii=False), file=f)


def predecessor_done(state, order):
    if state["running"] or len(state["jobs"]) != len(order):
        return False
    return all(
        r["id"] == j[0] and r["command"] == j[1] and r["status"] in GOOD
        for r, j in zip(state["jobs"], order, strict=True)
    )


def run(jobs):
    frozen = read(OUT / "plan.json")
    order = read(coord.OUT / "plan.json")["order"]
    if len(order) != 86 or sha(coord.OUT / "plan.json") != frozen["after"]:
        raise ValueError("Different predecessor")
    initial = progress(jobs)
    state = {
        "started": stamp(),
        "pid": os.getpid(),
        "directory": str(OUT.relative_to(ROOT)),
        "poll_seconds": 60,
    }
    idle, due = None, 0
    with (coord.OUT / "service.lock").open("rb") as guard:
        while True:
            prior = read(coord.OUT / "queue.json")
            total = sum(r["status"] in GOOD for r in prior["jobs"])
            ready = predecessor_done(prior, order)
            if ready:
                try:
                    fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    ready = False
            now = time.monotonic()
            if not ready or compute_pids():
                idle = None
            elif idle is None:
                idle = now
            elif now - idle >= 60:
                break
            note = f"前序座標 QAT {total}/86。"
            if not ready:
                note += (
                    "等待前序完成並釋放服務鎖。"
                    if prior["running"]
                    else "前序尚有失敗或未完成項目，暫停交接。"
                )
            else:
                note += "等候 GPU 連續兩次檢查閒置。"
            update(state, initial, resources(), note=note)
            if now >= due:
                monitor()
                print(stamp(), note, flush=True)
                due = now + 600
            time.sleep(min(60, max(0.1, due - time.monotonic())))
        if not predecessor_done(read(coord.OUT / "queue.json"), order):
            raise ValueError("Predecessor changed during handoff")
        if not all(
            (ROOT / p).is_file() and (ROOT / p).stat().st_size
            for r in prior["jobs"]
            for p in r["outputs"]
        ):
            raise ValueError("Missing coordinate result")
        if manifest(jobs) != {k: v for k, v in frozen.items() if k != "detectors"}:
            raise ValueError("Sources changed before handoff")
        write(
            OUT / "handoff.json",
            {"at": stamp(), "after": frozen["after"], "completed": total},
            mutable=True,
        )
        return execute(jobs, directory=OUT, publish=report, heartbeat=monitor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "run", "status"))
    action = parser.parse_args().action
    if action == "status":
        for directory in (coord.OUT, OUT):
            state = read(directory / "queue.json")
            print(
                directory.name,
                state["updated"],
                state["counts"],
                state["active"],
                state["note"],
            )
            for r in state["jobs"]:
                if r["status"] in ("failed", "blocked"):
                    print(r["id"], r.get("error", r.get("blocked_by")))
        return
    jobs = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage(jobs)
        report()
        print(stamp(), len(jobs), "jobs", flush=True)
        if action == "run":
            return run(jobs)


if __name__ == "__main__":
    raise SystemExit(main())
