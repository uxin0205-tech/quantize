"""Browse the snapshot or reconstruct the original, hash-checked experiment layout."""

import argparse
import base64
import csv
import hashlib
import json
import os
import runpy
import shutil
import sys
import zipfile
from collections import Counter
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "03-Combined"
WORK = ROOT / ".work/quantize"
QUEUE = Path("runs/final06/thesis/review/04-main/queue.json")
STUDY = WORK / "runs/final06/study27"
RECORDS = BOOK / "data/1227"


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
            raise ValueError(f"與程式清單不符，請檢查 {v['source']}")
    print(f"已核對 {len(records)} 個程式與研究檔案。")
    verify_publication()
    verify_study(records)
    if (ROOT / "01-YOLO/data/stepwise/manifest.json").is_file():
        replay = ROOT / "01-YOLO/code/07-stepwise/verify.py"
        runpy.run_path(str(replay))["verify"](ROOT)


def study_snapshot():
    plan = json.loads((RECORDS / "plan.json").read_bytes())
    status = json.loads((RECORDS / "status.json").read_bytes())
    with (RECORDS / "jobs.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return plan, status, rows


def verify_study(records):
    plan, snapshot, rows = study_snapshot()
    paths_by_id = {r["runtime"]: r["sha256"] for r in records}
    if (
        snapshot["plan_sha256"] != checksum(RECORDS / "plan.json")
        or snapshot["jobs_sha256"] != checksum(RECORDS / "jobs.csv")
        or plan["jobs"] != snapshot["total"]
        or [int(r["id"]) for r in rows] != list(range(1, plan["jobs"] + 1))
        or Counter(r["phase"] for r in rows)
        != {s["id"]: s["steps"] for s in plan["stages"]}
        or Counter(r["status"] for r in rows) != snapshot["counts"]
        or snapshot["complete"] != all(r["status"] == "done" for r in rows)
        or any(r["status"] == "done" and len(r["sha256"]) != 64 for r in rows)
        or any(paths_by_id["study27/" + k] != v for k, v in plan["protocols"].items())
    ):
        raise ValueError("1227 研究步驟或比較設計與封存紀錄不一致")
    for entry in plan["studies"].values():
        blob = (json.dumps(entry["data"], ensure_ascii=False, indent=2) + "\n").encode()
        if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise ValueError("研究設計原始記錄已變更")
    rom = json.loads((RECORDS / "fpga.json").read_bytes())
    tables = rom["tables"]
    if (
        len(tables) != 25
        or sum(bool(v["stride"]) for v in tables) != 9
        or sum(v["stored"] for v in tables) != 145443
        or sum(v["raw"] for v in tables) != 212418
        or sum(v["entries"] for v in tables) != 105143
        or len(rom["implementations"]) != 4
        or any(
            r["test"]["unique"] != 105143
            or not r["clocked"]["met"]
            or r["bram36"] + r["bram18"] / 2 != r["bram_equiv"]
            for r in rom["implementations"]
        )
    ):
        raise ValueError("查表容量或 FPGA 資源核對失敗")
    print(
        f"1227 研究設計與 {len(rows)} 步紀錄已核對，完成 {snapshot['counts'].get('done', 0)} 步。"
    )
    check_inputs()
    check_rom_studies(paths_by_id)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def lookup_example(index=None):
    """Reconstruct the published slice of the actual logistic table, including two boundaries."""
    doc = json.loads((RECORDS / "lookup.json").read_bytes())
    table = json.loads((RECORDS / "fpga.json").read_bytes())["tables"][0]
    lo, hi, step = doc["begin"], doc["end"], doc["step"]
    if (
        (lo, hi, step) != (64, 256, 64)
        or doc["raw_sha256"] != table["sha256"]
        or doc["delta_offset"] != table["header"] + 2 * table["base_count"]
        or doc["delta_offset"] + table["entries"] != table["stored"]
        or len(doc["bases"]) * step != hi - lo
        or len(doc["deltas"]) != hi - lo
        or len(doc["values"]) != hi - lo
    ):
        raise ValueError("差值表示例資料有異動")
    for i in range(lo, hi):
        group = i // step
        base = doc["bases"][group - lo // step]
        delta = doc["deltas"][i - lo]
        restored = base + delta
        if not -128 <= delta <= 127 or restored != doc["values"][i - lo]:
            raise ValueError("讀取基準與差值後無法還原")
        if index == i:
            print(f"YOLO logistic[{i}] 使用第 {group} 組，索引從 0 起算。")
            print(f"INT16 基準位址 {doc['header'] + group * 2}，數值 {base:,}")
            print(f"INT8 差值位址 {doc['delta_offset'] + i:,}，數值 {delta:+d}")
            print(f"{base:,} + ({delta:+d}) = {restored:,}，與原表相同。")


def shared_example(index=None):
    """Reproduce both fixed-field lookups from the small example included in the repository."""
    info = json.loads((RECORDS / "example.json").read_bytes())
    diff = info["delta"]
    if (
        len(diff) != 16
        or not all(-128 <= d <= 127 for d in diff)
        or [r["id"] for r in info["cases"]] != [231, 231]
    ):
        raise ValueError("示例的 INT8 差值不符")
    if index is not None:
        print("指定部署版以 INT16 基準加 INT8 差值還原。")
        print("YOLO logistic[150]　17,022 + (−38) = 16,984")
        print("\n以下是獨立研究版，兩張表共用第 231 組差值。")
        print(" ".join(f"{i:+d}" for i in diff))
    for r in info["cases"]:
        for i in range(16):
            pos = 15 - i if r["reverse"] else i
            value = ~diff[pos] if r["invert"] else diff[pos]
            y = r["base"] + value
            if y != r["values"][i]:
                raise ValueError("示例還原不一致")
            if index == i:
                mode = "反向讀取，逐位元取反" if r["invert"] else "正向讀取"
                print(
                    f"{r['name']}[{r['start'] + i}]　{mode}，讀取位置 {pos} 的 {diff[pos]}"
                )
                print(f"  {r['base']:,} + ({value:+d}) = {y:,}")


def check_rom_studies(files):
    spec = json.loads((RECORDS / "shapes.json").read_bytes())
    narrow = json.loads((RECORDS / "rom-widths.json").read_bytes())
    widths = read_table(RECORDS / "rom-widths.csv")
    if (
        spec["sweep"] != checksum(RECORDS / "shapes.csv")
        or spec["design"] != files["study27/hardware/SHAPES.md"]
        or spec["encoder"] != files["study27/hardware/shapes.py"]
        or spec["decoder"] != files["study27/hardware/shape_read.py"]
        or spec["raw_sha256"] != [narrow["raw_sha256"][t] for t in ("s16", "m04")]
        or sum(int(t["extra_saving"]) > 0 for t in widths) != 8
        or narrow["total"]["selected"] != 145443
        or narrow["total"]["optional"] != 142287
    ):
        raise ValueError("查表輸入、程式或檔案統計有異動")
    for model, summary in narrow["models"].items():
        rows = [r for r in widths if r["model"] == model]
        for k, v in summary.items():
            field = "count" if k == "entries" else k
            actual = len(rows) if k == "tables" else sum(int(r[field]) for r in rows)
            if actual != v:
                raise ValueError(f"{model} 查表容量不符")
    variants = read_table(RECORDS / "shapes.csv")
    by_id = {(r["mode"], int(r["width"])): r for r in variants}
    groups = {mode for mode, _ in by_id}
    if (
        len(variants) != spec["cases"]
        or len(groups) != 11
        or set(by_id) != {(m, 1 << s) for s in range(3, 10) for m in groups}
    ):
        raise ValueError("共用區段的對照組不完整")
    for (mode, n), r in by_id.items():
        b = int(r["blocks"])
        expected = (
            432
            + 4438
            + b * (2 if mode == "literal" else 4)
            + n * (int(r["unique_delta"]) + 2 * int(r["unique_wide"]))
        )
        if (
            b * n != 102400
            or expected != int(r["total_bytes"])
            or expected
            != sum(
                int(r[k + "_bytes"])
                for k in ("directory", "map", "delta", "wide", "fixed")
            )
        ):
            raise ValueError("查表區段或索引大小不符")
    if int(by_id["global_xy", 16]["total_bytes"]) != 45382:
        raise ValueError("共用表的容量有異動")
    check_shift(files, spec, by_id)
    audit = BOOK / "code/03-lookup-tables/fpga/verify.py"
    runpy.run_path(str(audit))["validate"](
        RECORDS, files, ("ports", "width", "shape-rtl", "shift-rtl", "matched")
    )
    diagnosis = BOOK / "code/05-report/study27/verify_report.py"
    evidence = runpy.run_path(str(diagnosis))
    areas = (
        ("01-YOLO", "02-MambaPose")
        if (ROOT / "02-MambaPose/data/transitions.json").exists()
        else ("01-YOLO",)
    )
    evidence["check_transitions"](ROOT, files, areas)
    if not json.loads((RECORDS / "status.json").read_bytes())["complete"]:
        evidence["check_thresholds"](ROOT, "yolo")
        if (ROOT / "02-MambaPose/data/thresholds.json").is_file():
            evidence["check_thresholds"](ROOT, "mamba")
    cases = json.loads((RECORDS / "pipeline.json").read_bytes())
    reduced = read_table(RECORDS / "pipeline.csv")
    if (
        len(cases) != 16
        or len({(r["cut"], r["mode"]) for r in cases}) != 16
        or any(
            any(str(a[k]) != v for k, v in b.items())
            or a["continuous"] != 105143
            or a["latency"] != 2 + a["group_reg"] + a["merge_reg"]
            or (a["met"] and min(a["setup_ns"], a["hold_ns"]) < 0)
            for a, b in zip(cases, reduced, strict=True)
        )
    ):
        raise ValueError("FPGA 延遲紀錄有異動")
    shared_example()
    lookup_example()
    print("已核對 16 組管線時序、77 組共用查表容量與 192 筆部署版查表。")


def check_shift(files, spec, controls):
    proof = json.loads((RECORDS / "shift.json").read_bytes())
    rows = read_table(RECORDS / "shift.csv")
    if (
        proof["prior"] != spec["sweep"]
        or proof["result"] != checksum(RECORDS / "shift.csv")
        or proof["raw_sha256"] != spec["raw_sha256"]
        or any(files["study27/hardware/" + k] != v for k, v in proof["sources"].items())
        or len(rows) != 4
        or {r["mode"] for r in rows} != {"global", "shift", "global_xy", "shift_xy"}
    ):
        raise ValueError("差值右移的來源有異動")
    for r in rows:
        parent = controls[r["parent"], 16]
        n = int(r["unique_delta"])
        if (
            int(r["bytes"]) != 432 + 25600 + 16 * n + 4352 + 4438
            or int(r["saved_vs_parent"]) != int(parent["total_bytes"]) - int(r["bytes"])
            or int(r["positions"]) != 105143
            or sum(int(r[f"shift_{k}"]) for k in range(4)) != 6264
        ):
            raise ValueError("查表長度或右移次數有誤")
        if r["mode"] == r["parent"]:
            if parent["sha256"] != r["sha256"]:
                raise ValueError("使用了不同的查表控制組")
        elif (
            int(r["forced"]) + int(r["additional"]) != n
            or int(r["rejection_tests"]) != 55
        ):
            raise ValueError("差值向量數目或反例測試有異動")
    print("已核對相同欄位長度下的 4 組右移與翻轉比較。")


def check_inputs():
    info = json.loads((RECORDS / "calibration.json").read_bytes())
    y = ROOT / "01-YOLO/data"
    labels = read_table(y / "label-check.csv")
    masks = read_table(y / "mask-check.csv")
    if (
        (info["unique_images"], info["unique_boxes"]) != (511, 2032)
        or info["n"] != len(info["schedule"])
        or info["n"] != 14
        or [(int(r["seed"]), int(r["annotations"])) for r in labels]
        != [(1220, 507), (1221, 992), (1222, 534)]
        or not all(
            r["annotations"] == r["polygon"] == r["corrected_ge50"]
            and float(r["corrected_min_iou"]) > 0.999
            and r["v1"] != r["v2"]
            for r in labels
        )
    ):
        raise ValueError("校正圖和人框紀錄不符")
    outcomes = {r["det"]: r for r in read_table(y / "calibration-results.csv")}
    changes = read_table(y / "calibration-differences.csv")
    if (
        set(outcomes) != {"compact", "balanced", "r27b", "r27c"}
        or len({r["pose_sha"] for r in outcomes.values()}) != 1
        or len(changes) != 4
        or {(r["before"], r["after"], r["metric"]) for r in changes}
        != {
            (a, b, m)
            for a, b in (("balanced", "r27b"), ("compact", "r27c"))
            for m in ("person", "pose")
        }
    ):
        raise ValueError("校正對照或姿態模型不符")
    jobs = read_table(RECORDS / "calibration-jobs.csv")
    checks = {
        "detect": "detections_sha",
        "pose": "scores_sha",
        "ball": "sports_sha256",
        "reference": "sports_sha256",
    }
    for job, step in zip(jobs, info["schedule"], strict=True):
        key = checks.get(job["action"])
        if (
            job["state"] != "done"
            or len(job["sha256"]) != 64
            or any(job[k] != v for k, v in step.items())
            or (key and job["sha256"] != outcomes[job["input"]][key])
        ):
            raise ValueError("14 步校正補測紀錄不一致")
    for item in changes:
        metric = "person_AP" if item["metric"] == "person" else "AP"
        diff = float(outcomes[item["after"]][metric]) - float(
            outcomes[item["before"]][metric]
        )
        if abs(diff - float(item["difference"])) > 1e-7:
            raise ValueError("校正前後 AP 差值錯置")
    for subset, n in (("train", 192), ("check", 64)):
        levels = {r["level"]: r for r in masks if r["subset"] == subset}
        if (
            set(levels) != {"P3", "P4", "P5", "all"}
            or int(levels["all"]["maps"]) != n * 3
        ):
            raise ValueError("人物位置檢核不完整")
        for k in ("uniform_pct", "teacher_pct", "rolled_pct"):
            value = sum(float(levels[z][k]) for z in ("P3", "P4", "P5")) / 3
            if abs(value - float(levels["all"][k])) > 1e-9:
                raise ValueError("加權圖的統計不符")
    grids = json.loads((ROOT / "02-MambaPose/data/grid-start.json").read_bytes())
    for family in ("d", "u"):
        parts = [g for g in grids if g["family"] == family]
        if (
            len(parts) != 3
            or sum(g["count"] for g in parts) != 12994160
            or sum(g["groups"] for g in parts) != 254672
            or sum(g["matrices"] for g in parts) != 53
        ):
            raise ValueError("MambaPose 權重清單不符")
        for group in parts:
            values = group["alphabet"]
            delta = [right - left for left, right in pairwise(values)]
            units = [
                (left + right) / 2
                for left, right in zip(
                    [delta[0], *delta], [*delta, delta[-1]], strict=True
                )
            ]
            if (
                len(values) != 16
                or min(delta) <= 0
                or units != group["unit"]
                or sum(group["histogram"]) != group["count"]
            ):
                raise ValueError("量化碼表或權重數有誤")
    print("已核對 3 份 YOLO 人框紀錄、6 份 MambaPose 碼表和 14 步補測結果。")


def verify_publication():
    data = BOOK / "data"
    summary = json.loads((data / "snapshot.json").read_bytes())
    page = (ROOT / "index.html").read_bytes()
    for path in (data / "study.zip", BOOK / "summary.pdf", BOOK / "study.xlsx"):
        if base64.b64encode(path.read_bytes()) not in page:
            raise ValueError(f"下載檔與網頁內容不一致 {path.name}")
    with zipfile.ZipFile(data / "study.zip") as archive:
        seen = set()
        for line in archive.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ")
            if name in seen or hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(name)
            seen.add(name)
        if seen != set(archive.namelist()) - {"SHA256SUMS"} or len(seen) + 1 != len(
            archive.namelist()
        ):
            raise ValueError("資料包清單不完整")
        if archive.read("study.xlsx") != (BOOK / "study.xlsx").read_bytes():
            raise ValueError("資料包內的工作簿與網頁下載不符")
        guide = BOOK / "code/05-report/study27/verify_guide.py"
        runpy.run_path(str(guide))["check"](ROOT, archive)
        for name in ("AP", "QAT", "effects"):
            if (
                archive.read(f"03-Combined/checks/{name}.csv")
                != (data / f"{name}.csv").read_bytes()
            ):
                raise ValueError(name)
        for file in seen:
            if file.endswith(".svg"):
                category, name = file.split("/")
                if (ROOT / category / "figures" / name).read_bytes() != archive.read(
                    file
                ):
                    raise ValueError(file)
    for file, state, n in (
        ("progress", summary, 164),
        ("followup", summary["followup"], 20),
    ):
        with (data / f"{file}.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        totals = Counter(x["status"] for x in records)
        if (
            state["active"]
            or totals != state["counts"]
            or set(totals) - {"done", "reused"}
            or len({x["id"] for x in records}) != n
            or len(records) != n
        ):
            raise ValueError(f"{file} 與收尾紀錄不符")
    print(f"資料包 {len(seen)} 份檔案、報告、主佇列及追加佇列核對通過。")
    validation = json.loads((data / "validation.json").read_bytes())
    if "new_jobs" in validation or study_snapshot()[1]["complete"]:
        check_file = BOOK / "code/05-report/study27/verify_report.py"
        runpy.run_path(str(check_file))["check"](ROOT, page)
    elif validation["unique_pose_evaluations"] != 124 or any(
        validation[name] != checksum(data / f"{name}.csv") for name in ("AP", "effects")
    ):
        raise ValueError("第一階段評分或比較表有異動")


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
    if (WORK / "runs/final06/stepwise/design.json").is_file():
        stepwise_status()
        print("\n先前實驗")
    live = WORK / QUEUE
    if live.exists():
        state = json.loads(live.read_bytes())
        rows = state["jobs"]
        print(state["updated"], state.get("active") or state["note"])
    else:
        with (BOOK / "data/progress.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        print("1227 上傳時的實驗紀錄")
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
    extra = live.parents[1] / "followup/queue.json"
    if extra.is_file():
        followup = json.loads(extra.read_bytes())["jobs"]
    elif not live.exists():
        with (BOOK / "data/followup.csv").open(encoding="utf-8-sig") as f:
            followup = list(csv.DictReader(f))
    else:
        followup = []
    if followup:
        print(
            f"追加驗證　{sum(j['status'] == 'done' for j in followup)} / {len(followup)}"
        )
    study_status()


def stepwise_status():
    program = ROOT / "01-YOLO/code/07-stepwise/status.py"
    runpy.run_path(str(program))["show"](ROOT)


def study_status():
    plan, archived, rows = study_snapshot()
    live = (STUDY / "itinerary.json").is_file()
    if live and checksum(STUDY / "itinerary.json") != plan["itinerary"]:
        print("本機研究清單不同，以下顯示上傳版紀錄。")
        live = False
    stamp = "本機" if live else f"上傳版 {archived['updated']}"
    print(f"\n1227 後續研究　{stamp}")
    total = 0
    for stage in plan["stages"]:
        phase = stage["id"]
        jobs = [r for r in rows if r["phase"] == phase]
        path = STUDY / (phase + "-queue.json")
        if live and path.is_file():
            jobs = json.loads(path.read_bytes())["jobs"]
            if len(jobs) != stage["steps"]:
                raise ValueError(f"本機 {phase} 工作數不符")
        elif live:
            status = "planned"
            if phase == "probe":
                if (STUDY / "pose/probe.json").is_file():
                    status = "done"
                elif (p := STUDY / "tasks/pose_fit-probe.json").is_file():
                    status = json.loads(p.read_bytes())["attempts"][-1]["state"]
            jobs = [{**r, "status": status} for r in jobs]
        n = sum(r["status"] == "done" for r in jobs)
        total += n
        print(f"  {stage['title']}　{n} / {stage['steps']}")
        for item in jobs:
            flag = item["status"]
            if flag in {"running", "interrupted", "failed", "blocked"}:
                desc = item.get("task") or " ".join([item["module"], *item["args"]])
                prefix = "處理中" if flag == "running" else "待處理"
                print(f"    {prefix}　{desc}")
    print(f"  合計　{total} / {plan['jobs']}")
    addition = json.loads((RECORDS / "calibration.json").read_bytes())
    file = STUDY / "calibration-queue.json"
    if live and file.is_file():
        jobs = json.loads(file.read_bytes())["jobs"]
        count = sum(j["status"] == "done" for j in jobs)
    elif (RECORDS / "calibration-jobs.csv").is_file():
        jobs = read_table(RECORDS / "calibration-jobs.csv")
        count = sum(j["state"] == "done" for j in jobs)
    else:
        count = 0
    print(f"  另計 YOLO 人框校正補測　{count} / {addition['n']}")
    if live and (file := STUDY / "closing.json").is_file():
        state = json.loads(file.read_bytes())
        label = {
            "running": "執行中",
            "stopped": "已中止，請檢查執行紀錄",
            "generated": "已產生本機圖表與報告",
            "verified": "整份報告已核對",
            "published": "已上傳並核對遠端版本",
        }[state["status"]]
        step = state.get("active") or ""
        print(f"  後續評分與報告　{label}　{step}".rstrip())
        print(f"  最後記錄　{state['updated']}")
        if state.get("outputs"):
            print("  本機報告　.work/quantize/runs/final06/study27/share/index.html")


def main():
    parser = argparse.ArgumentParser(description="YOLO、MambaPose、兩者串接")
    parser.add_argument(
        "action",
        choices=("status", "stepwise", "verify", "prepare", "run", "lookup"),
        nargs="?",
        default="status",
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    cmd = parser.parse_args()
    if cmd.action == "status":
        return status()
    if cmd.action == "stepwise":
        return stepwise_status()
    if cmd.action == "verify":
        return verify()
    if cmd.action == "lookup":
        if cmd.args[:1] == ["logistic"]:
            if len(cmd.args) != 2 or cmd.args[1] not in {
                str(k) for k in range(64, 256)
            }:
                parser.error(
                    "公開範例的索引為 64 至 255，例如 python3 quantize.py lookup logistic 150"
                )
            return lookup_example(int(cmd.args[1]))
        if len(cmd.args) > 1 or (
            cmd.args and cmd.args[0] not in {str(k) for k in range(16)}
        ):
            parser.error("請輸入組內位置 0 至 15，例如 python3 quantize.py lookup 7")
        return shared_example(int(cmd.args[0]) if cmd.args else 0)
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
