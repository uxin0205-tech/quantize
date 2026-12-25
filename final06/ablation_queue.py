"""Restartable 06 factorial and transfer evaluation queue. Scores never choose later arms."""

import argparse
import json
import sys
import traceback

from .ablation import DESIGN, INTEGRATED, STUDY, M, Y, model, validate, verify_package
from .protocol import ROOT, read, sha, write
from .queue import execute, stamp
from .system_catalog import save_text, write_csv
from .system_eval import BASE, HERE
from .worklist import Job


def plan():
    jobs = []

    def add(tag, cmd, output, mem=0, after=(), module="ablation"):
        label = "-".join(cmd.split())
        if set(after) - {j.name for j in jobs}:
            raise ValueError((label, after))
        jobs.append(
            Job(tag, label, f"final06.{module} {cmd}", (output,), mem, tuple(after))
        )

    def pack(tag, name):
        add(tag, "pack " + name, model(name) / "model.json", 7200)

    def score(y, m, after=()):
        add(
            "m04",
            f"score {y} {m}",
            HERE / "scores" / f"{y}-{m}" / "proof.json",
            6000,
            after,
        )

    def formal(name):
        add(
            "s16",
            "baseball " + name,
            STUDY / "baseball" / (name + ".json"),
            10500,
            ["pack-" + name] if name in Y else (),
        )

    formal("balanced")
    for y in Y:
        pack("s16", y)
    for y in Y:
        formal(y)
    for y in Y:
        add(
            "s16",
            "detect " + y,
            HERE / "detections" / y / "proof.json",
            8000,
            ["pack-" + y],
        )
        add(
            "m04",
            "person " + y,
            STUDY / "person" / y / (BASE + "-scores.json"),
            0,
            ["detect-" + y],
        )
        add("m04", "crops " + y, HERE / "crops" / y / "proof.json", 0, ["detect-" + y])
        score(y, "w6467", ["crops-" + y])
    for m in M:
        pack("m04", m)
    for m in M:
        score("compact", m, ["pack-" + m])
    for phase, profiles in (("Y", Y), ("M", M)):
        prereq = [
            f"score-{k}-w6467" if phase == "Y" else "score-compact-" + k
            for k in profiles
        ]
        add(
            "system",
            "compare " + phase,
            STUDY / (phase + ".json"),
            0,
            prereq,
            "ablation_analysis",
        )
    for m in INTEGRATED:
        score("balanced", m)
    add(
        "system",
        "compare transfer",
        STUDY / "transfer.json",
        0,
        ["score-balanced-" + m for m in INTEGRATED],
        "ablation_analysis",
    )
    for y in ("balanced", "compact"):
        out = STUDY / (y + "-w6467-video.json")
        cmd = f"final06.run_video --s16 {y} --m04 w6467 --out {out.relative_to(ROOT)}"
        jobs.append(Job("system", "video-" + y, cmd, (out,), 9500))
    add(
        "system",
        "video compare",
        STUDY / "video.json",
        0,
        ["video-balanced", "video-compact"],
        "ablation_analysis",
    )
    return jobs


def snapshot():
    q = read(STUDY / "queue.json")
    status = {k: q[k] for k in ("updated", "active", "counts", "gpu", "note")}
    log = STUDY / "logs" / (str(q["active"]) + ".log")
    if log.is_file():
        status.update(log_bytes=log.stat().st_size, log_mtime=log.stat().st_mtime)
    with (STUDY / "monitor.jsonl").open("a") as f:
        print(json.dumps(status, ensure_ascii=False), file=f)
    lines = [
        "# 第 06 組量化消融實驗",
        "",
        q["updated"] + "　" + q["note"],
        "",
        "[執行進度](STATUS.md) · [完整任務](jobs.csv) · [固定設計](../design.csv)",
        "",
        "所有串接採用 5,000 張 COCO 影像、單類人框門檻 0.25、B1 和 Joint4。原版 Pose AP 為 70.941。只有完整結果才會列入。",
        "",
        "| 配置 | 球 AP | 球棒 AP | MLB 球 F1 | 人框 AP | 串接 Pose AP | 姿態 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = [
        ("balanced", "w6467"),
        ("compact", "w6467"),
        *((y, "w6467") for y in Y),
        ("compact", "table4"),
        *(("compact", m) for m in M),
        *(("balanced", m) for m in INTEGRATED),
    ]
    rows = []
    for y, m in pairs:
        if y == "compact":
            ball = STUDY.parent.parent / "s16/formal/p6_t4_t6_z1fp.json"
        else:
            ball = STUDY / "baseball" / (y + ".json")
        score = HERE / "scores" / (y + "-" + m) / "proof.json"
        pp = (
            (STUDY if y in Y else STUDY.parent) / "person" / y / (BASE + "-scores.json")
        )
        bbox = read(pp)["result"]["AP"] if pp.exists() else None
        res = read(score)["scores"] if score.exists() else {}
        if res and res["images"] != 5000:
            raise ValueError("Incomplete scores")
        if ball.exists():
            d = read(ball)
            bb = d["bbat"]
            stats = [
                100 * bb["ball_ap"]["AP50_95"],
                100 * bb["bat_ap"]["AP50_95"],
                100 * d["mlb"]["ball"]["f1"],
            ]
        else:
            stats = [None] * 3
        values = [*stats, bbox, res.get("AP"), res.get("F1")]
        rows.append([y, m, *values])
        lines.append(
            "| "
            + y
            + "-"
            + m
            + " | "
            + " | ".join("—" if v is None else f"{v:.3f}" for v in values)
            + " |"
        )
    for k in ("Y", "M", "transfer", "video"):
        f = STUDY / (k + ".md")
        if f.is_file():
            lines += ["", f.read_text()]
    write_csv(
        STUDY / "scores.csv",
        [
            "S16",
            "M04",
            "球 AP",
            "球棒 AP",
            "MLB 球 F1",
            "人框 AP",
            "Pose AP",
            "姿態 F1",
        ],
        rows,
    )
    save_text(STUDY / "RESULTS.md", "\n".join(lines) + "\n")


def publish():
    try:
        snapshot()
    except (KeyError, ValueError, TypeError, OSError, IndexError, ArithmeticError):
        traceback.print_exc()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("stage", "run", "status", "report"))
    act = p.parse_args().action
    if act == "status":
        q = read(STUDY / "queue.json")
        print(q["updated"], q["active"], q["counts"], q["note"])
        for j in q["jobs"]:
            if j["status"] in ("blocked", "failed"):
                print(j["id"], j.get("error", j.get("blocked_by")))
        return
    if act == "report":
        return snapshot()
    validate()
    jobs = plan()
    if len({j.name for j in jobs}) != len(jobs) or len(
        {j.outputs for j in jobs}
    ) != len(jobs):
        raise ValueError("Duplicate queue entry")
    for n in (*Y, *M):
        if (model(n) / "model.json").exists():
            verify_package(n, full=False)
    manifest = {
        "inputs": sha(HERE / "sources.json"),
        "design": sha(DESIGN),
        "jobs": [[j.name, j.cmd, list(j.after)] for j in jobs],
        "bootstrap": {
            "draws": 10000,
            "seed": 1213,
            "individual": 0.95,
            "four_primary": 0.9875,
        },
        "primary": "Main effects of nonuniform weights and feedback on B1 Pose AP for S16 and M04",
    }
    write(STUDY / "plan.json", manifest)
    write_csv(
        STUDY / "jobs.csv",
        ["順序", "工作", "環境", "命令", "相依", "輸出"],
        [
            [
                i,
                j.name,
                j.tag,
                j.cmd,
                ",".join(j.after),
                str(j.outputs[0].relative_to(ROOT)),
            ]
            for i, j in enumerate(jobs, 1)
        ],
    )
    print(
        stamp(),
        len(jobs),
        "steps",
        sum(j.ready() for j in jobs),
        "available",
        flush=True,
    )
    if act == "run":
        return execute(jobs, directory=STUDY, publish=publish, heartbeat=publish)


if __name__ == "__main__":
    sys.exit(main())
