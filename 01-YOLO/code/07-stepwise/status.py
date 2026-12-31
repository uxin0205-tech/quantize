"""Concise, read-only progress report for the sequential YOLO study."""

import json
from datetime import datetime
from pathlib import Path

TRACKS = {"free": "自由比較", "balanced": "固定 7/4/7/7", "compact": "固定 6/4/6/6"}
ZONES = {"backbone": "骨幹", "neck": "融合區", "detect": "人框頭", "pose": "球類頭"}


def read(f):
    return json.loads(f.read_bytes())


def label(key):
    return "／".join(
        m.upper() if m[-1].isdigit() else m.capitalize() for m in key.split("_")
    )


def show(root):
    out = root / ".work/quantize/runs/final06/stepwise"
    print("YOLO 逐區量化")
    if not (out / "design.json").is_file():
        report = root / "01-YOLO/stepwise.md"
        print(
            f"本機沒有執行中的紀錄。{'請看 01-YOLO/stepwise.md。' if report.exists() else ''}"
        )
        return
    calibration = out / "calibration.json"
    if calibration.is_file():
        count = len(read(calibration)["models"])
        print(f"校正完成 {count} 種壓縮配置，另有 W8 對照。")
    if (out / "screen.json").is_file():
        dev, mirror = (len(list((out / k).glob("*.json"))) for k in ("dev", "mirror"))
        print(f"已評分的不同配置含 W8，原圖 {dev} 組，翻轉圖 {mirror} 組。")
    for t, title in TRACKS.items():
        steps = sorted((out / "decisions").glob(t + "-*.json"))
        if steps:
            last = read(steps[-1])
            print(f"{title} 已選 {len(steps)}/4 區，{label(last['winner'])}。")
    b = out / "budget"
    if (b / "grid.json").is_file():
        rows = read(b / "grid.json")
        pool = {r["key"]: r for r in rows["rows"]}
        print(f"已比較 {len(pool)} 組容量，{len(rows['front'])} 組位於 Pareto 前緣。")
        for p in rows["offers"]:
            if p["key"]:
                k = p["key"]
                title = (
                    f"最多退 {p['peak']:g} 點"
                    if "peak" in p
                    else f"容量上限 {p['bytes']:,} B"
                )
                print(f"{title}　{label(k)}　{pool[k]['bytes']:,} B")
    elif (b / "axes.json").is_file():
        print(f"正在核對容量，預計比較 {read(b / 'axes.json')['paired']} 組。")
    elif (b / "design.json").is_file():
        print(
            f"容量篩選已納入 {len(read(b / 'design.json')['layout']['trunks'])} 組骨幹和融合區。"
        )
    if (out / "formal-plan.json").is_file():
        plan = read(out / "formal-plan.json")
        done = [
            name
            for name in plan["models"]
            if (out / "formal" / (name + ".json")).exists()
        ]
        print(f"串接驗證已完成 {len(done)}/{len(plan['models'])} 組。")
        target = plan["activation_parent"]
        if target in done:
            item = read(out / "formal" / (target + ".json"))
            print(
                f"開發集折衷配置 {label(item['key'])} 的串接 Pose AP 為 {item['scores']['AP']:.3f}。"
            )
        for name in ("free", "balanced", "compact"):
            tag = next(
                x["tag"]
                for x in plan["comparisons"]
                if x["kind"] == name and x["region"] == 4
            )
            if tag in done:
                ap = read(out / "formal" / (tag + ".json"))["scores"]["AP"]
                print(f"{TRACKS[name]} 的串接 Pose AP 為 {ap:.3f}。")
    path = max(
        (out / "jobs").glob("*.json"), key=lambda f: f.stat().st_mtime_ns, default=None
    )
    if path:
        job = read(path)[-1]
        stamp = job.get("end", job.get("last", job["start"]))
        state = {
            "complete": "完成",
            "failed": "失敗",
            "yielded": "已讓出 GPU",
            "running": "執行中",
            "interrupted": "已中斷",
        }.get(job["state"], job["state"])
        if (
            job["state"] == "running"
            and (
                datetime.now().astimezone() - datetime.fromisoformat(stamp)
            ).total_seconds()
            > 600
        ):
            state = "超過 10 分鐘未更新，需確認"
        print(f"最近紀錄 {stamp}　{job['name']}　{state}")
        if job["name"] == "screen" and job["state"] == "running":
            lines = (path.parent / job["log"]).read_text().splitlines()
            starts = [s.split() for s in lines if s.startswith("begin ")]
            if starts:
                _, t, z, k, n = starts[-1]
                print(
                    f"正在比較{TRACKS[t]}的{ZONES[z]}，起點為 {label(k)}，共 {n} 個候選。"
                )
    if (out / "outcomes.json").exists():
        print("串接分數和配對區間已核對。")


if __name__ == "__main__":
    show(Path(__file__).resolve().parents[3])
