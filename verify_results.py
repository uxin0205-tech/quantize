"""Check the published 1224 evidence offline. No training or GPU is required."""

import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

RESULTS = Path(__file__).resolve().parent / "results"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, detail):
    if not ok:
        raise ValueError(f"核對失敗，請檢查 {detail}")


def evidence(z, path):
    return json.loads(z.read("evidence/" + path))


def verify_files(z):
    sources = rows("sources.csv")
    names = set(z.namelist())
    check(len(names) == len(z.namelist()), "ZIP 重複項目")
    paths = {"evidence/" + r["專案路徑"] for r in sources}
    check(len(paths) == len(sources) == 353, "來源總數")
    check(paths == {p for p in names if p.startswith("evidence/")}, "來源清單")
    for r in sources:
        path = "evidence/" + r["專案路徑"]
        check(hashlib.sha256(z.read(path)).hexdigest() == r["公開 SHA256"], path)
    for path in names - paths:
        check((RESULTS / path).read_bytes() == z.read(path), path)
    with ZipFile(RESULTS / "experiments.xlsx") as book:
        wb = ElementTree.fromstring(book.read("xl/workbook.xml"))
        check(len(wb.findall(".//{*}sheet")) == 46, "工作表數量")
        check(book.testzip() is None, "Excel 工作簿")


def verify_scores(z):
    audit = json.loads(z.read("audit.json"))
    data = rows("03-System/data.csv")
    models = {(m[0], m[1]): m for m in audit["models"]}
    check(len(models) == 61 and len(data) == 69, "模型與評分筆數")
    check(
        {r["組合 ID"] for r in data} == set(audit["verification"])
        and len(audit["verification"]) == len(data),
        "組合 ID",
    )
    used = set()
    metrics = {
        "Pose AP": "AP",
        "姿態 F1": "F1",
        "人框數": "boxes",
        "手腕 PCK": "wrists",
    }
    for r in data:
        name = r["組合 ID"]
        proof = evidence(z, r["分數證據"])
        scores = proof["scores"]
        check(audit["verification"][name] == r["配對檔 SHA256"], name)
        check(scores["images"] == 5000 and scores["box_threshold"] == 0.25, name)
        for column, key in metrics.items():
            check(float(r[column]) == scores[key], (name, column))
        if name == "reference":
            continue
        det = evidence(z, f"runs/final06/system/detections/{proof['s16']}/proof.json")
        check(det["boxes"] == scores["boxes"], (name, "人框來源"))
        check(proof["batch"] == det["batch"] == 1 and proof["joint_group"] == 4, name)
        check(det["bytes"] + proof["bytes"] == round(float(r["QMS MB"]) * 1e6), name)
        for label, key, source in [("YOLO", "s16", det), ("M04", "m04", proof)]:
            pair = (label, proof[key])
            used.add(pair)
            m = models[pair]
            check(m[2:4] == [r[label + " 位元"], r[label + " 配置"]], pair)
            check(m[4] == source["bytes"] and m[6] == source["qms"], pair)
            check(m[7] == source["with_fp_opcode"] == 0, pair)
    check(used == set(models), "模型索引")
    return [r for r in data if r["組合 ID"] != "reference"]


def verify_options(data):
    complete = [r for r in data if all(r[k] for k in ("球 AP", "球棒 AP", "MLB 球 F1"))]
    check(len(complete) == 60, "球類已測數")
    for row in rows("03-System/budgets.csv"):
        for key, pool in [("只看姿態", data), ("球類已測", complete)]:
            valid = [r for r in pool if float(r["QMS MB"]) <= float(row["上限 MB"])]
            best = max(valid, key=lambda r: (float(r["Pose AP"]), -float(r["QMS MB"])))
            check(best["組合 ID"] == row[key], (row["上限 MB"], key))


def verify_plan(z):
    base = "runs/final06/thesis/"
    status = evidence(z, base + "edition1224/status.json")
    plan = z.read("evidence/" + base + "coordinates/plan.json")
    check(hashlib.sha256(plan).hexdigest() == status["plan"], "同格座標計畫")
    jobs = rows("04-Innovation/queue.csv")
    arms = rows("04-Innovation/plan.csv")
    check(status["counts"] == {"todo": len(jobs)} and len(jobs) == 86, "佇列快照")
    fits = [
        j["命令"] for j in jobs if j["命令"].startswith("final06.coordinate_train fit ")
    ]
    expected = {
        f"final06.coordinate_train fit {seed} {r['代號']}"
        for seed in (1221, 1222, 1223)
        for r in arms
    }
    check(len(fits) == len(expected) == 24 and set(fits) == expected, "訓練計畫")


if __name__ == "__main__":
    with ZipFile(RESULTS / "quantization.zip") as bundle:
        verify_files(bundle)
        verify_options(verify_scores(bundle))
        verify_plan(bundle)
    print(
        "核對通過。353 份來源、46 張工作表、69 筆評分、61 個模型設定及 86 項排程快照。"
    )
