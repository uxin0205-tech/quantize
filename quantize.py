"""Browse the snapshot or reconstruct the original, hash-checked experiment layout."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "03-Combined"
WORK = ROOT / ".work/quantize"
QUEUE = Path("runs/final06/thesis/review/04-main/queue.json")


def paths():
    with (BOOK / "code/paths.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    records = paths()
    for key in ("source", "runtime"):
        names = [v[key] for v in records]
        if len(set(names)) != len(names) or any(
            Path(n).is_absolute() or ".." in Path(n).parts for n in names
        ):
            raise ValueError(f"Duplicate or unsafe {key} path")
    for v in records:
        f = ROOT / v["source"]
        if checksum(f) != v["sha256"]:
            raise ValueError(f"與 1226 記錄不符，請檢查 {v['source']}")
    print(f"已核對 {len(records)} 個程式與研究檔案。")


def prepare():
    # Preserve original module names, __file__ lookups, package hashes and subprocess working directories.
    # Never copy datasets, weights or live experiment outputs into a snapshot.
    for entry in paths():
        src = ROOT / entry["source"]
        rel = Path(entry["runtime"])
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or rel.parts[0] in {"runs", "deploy", "release_final06"}
        ):
            raise ValueError(f"Invalid runtime target {rel}")
        dest = WORK / rel
        if dest.exists():
            if checksum(dest) == checksum(src):
                continue
            raise SystemExit(f"保留既有檔案，未覆寫 {dest}。請先核對與 {src} 的差異。")
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)
    for name in ("yolo", "mambapose"):
        sibling = ROOT.parent / name
        link = WORK.parent / name
        if sibling.is_dir() and not link.exists() and not link.is_symlink():
            link.symlink_to(sibling, target_is_directory=True)
    print("已建立 .work/quantize 的原始模組結構。", flush=True)


def status():
    live = WORK / QUEUE
    if live.exists():
        state = json.loads(live.read_bytes())
        rows = state["jobs"]
        print(state["updated"], state.get("active") or state["note"])
    else:
        with (BOOK / "data/progress.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        print("1226 上傳時的實驗紀錄")
    for label, prefix in [
        ("整體", ""),
        ("YOLO QAT", "train-roi"),
        ("MambaPose QAT", "fit-cr"),
        ("MambaPose 完整評分", "score-cr"),
    ]:
        subset = [r for r in rows if r["id"].startswith(prefix)]
        good = sum(j["status"] in ("reused", "done") for j in subset)
        print(f"{label}　{good} / {len(subset)}")
    issues = [r["id"] for r in rows if r["status"] in ("failed", "blocked")]
    if issues:
        print("待處理", "、".join(issues))


def main():
    parser = argparse.ArgumentParser(description="YOLO、MambaPose、兩者串接")
    parser.add_argument(
        "action",
        choices=("status", "verify", "prepare", "run"),
        nargs="?",
        default="status",
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    cmd = parser.parse_args()
    if cmd.action == "status":
        return status()
    if cmd.action == "verify":
        return verify()
    if cmd.action == "run" and (
        not cmd.args
        or cmd.args[0].replace(".", "/") + ".py" not in {r["runtime"] for r in paths()}
    ):
        parser.error("請提供程式對照表內的模組名稱，例如 research06.report")
    prepare()
    if cmd.action == "run":
        os.chdir(WORK)
        os.execv(sys.executable, [sys.executable, "-B", "-m", *cmd.args])


if __name__ == "__main__":
    main()
