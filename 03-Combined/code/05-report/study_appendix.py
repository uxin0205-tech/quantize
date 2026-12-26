"""Analyses added for the 1224 publication, with the queue recorded separately."""

import csv
from statistics import mean

from . import site_plan as prior
from .coordinate_plan import ARMS, SEEDS
from .coordinate_plan import OUT as QUEUE
from .protocol import read, sha
from .system_eval import HERE

STATUS = QUEUE.parent / "edition1224/status.json"
JOINT_FILES = [HERE / "scores/compact-w8/s16-m04-joints.csv"] + [
    prior.score_dir(s, a) / "s16-m04-joints.csv"
    for a in ("vector", "decoded")
    for s in SEEDS
]
EVIDENCE = [
    STATUS,
    QUEUE / "jobs.csv",
    QUEUE / "initial.csv",
    QUEUE / "plan.json",
    *JOINT_FILES,
]
PAIRS = [
    ("鼻", "nose"),
    ("眼", "eye"),
    ("耳", "ear"),
    ("肩", "shoulder"),
    ("肘", "elbow"),
    ("腕", "wrist"),
    ("髖", "hip"),
    ("膝", "knee"),
    ("踝", "ankle"),
]
QUESTIONS = {
    "xy": "固定學生選格，加入每軸 Smooth L1",
    "joint": "依起始模型的關節偏移調整權重",
    "scale": "依裁切尺度和標註面積調整誤差",
    "oks": "依人體面積與關節容差調整誤差",
    "low": "減弱座標梯度，觀察特徵和選格",
    "high": "加強座標梯度，觀察定位和選格",
    "agree": "只修正學生與 W8 選格相同的關節",
    "dual": "結合選格分數懲罰與同格座標",
}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def joint_table():
    # Left and right are averaged separately for displacement. Pool labelled
    # hits for PCK to recover exactly the evaluator's bilateral denominator.
    diagnostics = records(QUEUE / "initial.csv")
    source = [{r["joint"]: r for r in records(p)} for p in JOINT_FILES]
    if len(diagnostics) != 108:
        raise ValueError("Incomplete prior coordinate evidence")
    for i, arm in enumerate(("vector", "decoded")):
        for title, suffix in PAIRS:
            keys = (
                [suffix] if suffix == "nose" else ["left_" + suffix, "right_" + suffix]
            )
            subset = [r for r in diagnostics if r["arm"] == arm and r["joint"] in keys]
            if len(subset) != 3 * len(keys):
                raise ValueError((arm, suffix))

            def pooled(table, keys=keys):
                return (
                    100
                    * sum(int(table[k]["hits"]) for k in keys)
                    / sum(int(table[k]["labelled"]) for k in keys)
                )

            original = pooled(source[0])
            pck = mean(pooled(v) for v in source[1 + i * 3 : 4 + i * 3])
            if suffix == "wrist":
                official = mean(
                    read(prior.score_dir(s, arm) / "proof.json")["scores"]["wrists"]
                    for s in SEEDS
                )
                if abs(official - pck) > 1e-9:
                    raise ValueError("Wrist PCK replay failed")
            yield [
                arm,
                title,
                *(
                    mean(float(r[col]) for r in subset)
                    for col in ("agreed_pct", "mean_px_agreed", "p90_px_agreed")
                ),
                original,
                pck,
                pck - original,
            ]


def tables(book, tab):
    y = book["Y 同位元"]["rows"]
    targets = []
    for index in (5, 1, 2, 3, 4):
        best, runner, *_ = sorted(y, key=lambda r: -r[index])
        targets.append(
            [
                book["Y 同位元"]["headers"][index],
                best[0],
                best[index],
                runner[0],
                runner[index],
                best[index] - runner[index],
                best[5],
            ]
        )
    tab(
        0,
        "Y 任務取捨",
        "目標|最高方法|最高值|次高方法|次高值|前兩名差|最高方法的 Pose AP",
        targets,
        "僅比較固定 M04 的十種融合區方法。各指標分開排序，不能跨欄相加。",
    )
    tab(
        1,
        "M 關節診斷",
        "方法|部位|選格一致 %|同格平均 px|同格 P90 均值 px|W8 PCK|學生 PCK|PCK 差",
        joint_table(),
        "選格一致處才計算偏移，各側和種子等權。PCK 依人工標註彙總左右命中，含漏檢，最後平均三種子。",
    )
    runs = [r for r in book["系統 完整串接"]["rows"] if r[0] != "reference"]
    measured = [r for r in runs if all(r[i] is not None for i in (8, 9, 10))]
    if (len(runs), len(measured)) != (68, 60):
        raise ValueError("Unexpected 1224 coverage")
    front = []
    for r in sorted(runs, key=lambda x: (x[5], -x[1])):
        if not front or r[1] > front[-1][1]:
            front.append(r)
    tab(
        2,
        "系統 容量前緣",
        "組合 ID|QMS bytes|合計 MB|Pose AP|差原版|腕 PCK|球 AP|球棒 AP|MLB 球 F1",
        ([r[0], round(r[5] * 1e6), r[5], r[1], r[2], r[4], *r[8:11]] for r in front),
        "以兩個檔案的實際 bytes 升序，僅列高於所有較小配置的 AP。未計延遲、常駐、影片和球類門檻。",
    )
    budgets = []
    for limit in (16.2, 17.1, 18.5, 19, 21.2, 23, 25, 28):
        first, full = [
            max((r for r in pool if r[5] <= limit), key=lambda r: (r[1], -r[5]))
            for pool in (runs, measured)
        ]
        budgets.append(
            [
                limit,
                first[0],
                first[5],
                first[1],
                full[0],
                full[5],
                full[1],
                first[1] - full[1],
            ]
        )
    tab(
        2,
        "系統 容量選型",
        "上限 MB|只看姿態|MB|AP|球類已測|MB|AP|AP 差",
        budgets,
        "容量上限是說明用例。球類已測要求同一 YOLO 有 BBAT 球與球棒 AP 及 MLB 球 F1。",
    )
    status = read(STATUS)
    if status["plan"] != sha(QUEUE / "plan.json") or status["counts"] != {"todo": 86}:
        raise ValueError("1224 snapshot changed")
    jobs = records(QUEUE / "jobs.csv")
    for arm in ARMS:
        fits = [
            j["命令"]
            for j in jobs
            if j["命令"].startswith("final06.coordinate_train fit ")
            and j["命令"].endswith(" " + arm)
        ]
        if [int(v.split()[-2]) for v in fits] != list(SEEDS):
            raise ValueError(arm)
    tab(
        3,
        "驗證 同格座標計畫",
        "代號|方法|預設訓練目標|起始梯度比例|種子數|狀態",
        (
            [
                k,
                v,
                QUESTIONS[k],
                {"low": "10%", "high": "50%"}.get(k, "25%"),
                3,
                "待驗證",
            ]
            for k, v in ARMS.items()
        ),
        "只列計畫。比例指起始時座標項與向量項的梯度範數比，實際係數以更新集估計。",
    )
    tab(
        4,
        "紀錄 追加佇列",
        list(jobs[0]),
        (list(r.values()) for r in jobs),
        "2026-12-25 13:27 台北時間。86 項尚待前序 GPU 工作釋放資源，與已完成的 358 筆工作分開。",
    )
