"""Combine separate development controls, official B1 scores, and paired uncertainty."""

import argparse

from .method_plan import CONTROLS, LAB, PAIRS, SYSTEM, M, Y, config, plan
from .protocol import read, sha, write
from .system_catalog import save_text, write_csv

LABELS = {
    "compact": "原精簡版",
    "w6467": "6／4／6／7",
    "uniform4": "均勻 W4",
    "lsq4": "LSQ4",
    "table4": "分區碼表 T4",
    "feature4": "特徵加權 F4",
    "bit-combined": "僅 SS2D 時間校正",
    "ygate": "門檻加權框座標",
    "yequal": "等權框座標",
    "yroll": "錯位加權框座標",
    "yfour": "全區 4 位元",
    "ylut": "精簡版查表壓縮",
    "ynw4": "頸部 W4",
    "ynlsq4": "頸部 LSQ4",
    "ynsd4": "頸部 SD4",
    "ynlssd4": "頸部學習 SD4",
    "ynf4": "頸部 F4",
    "msd4": "前三區 SD4",
    "mlssd4": "前三區學習 SD4",
    "mscan": "只換 SS2D 為 SD4",
    "mscanls": "只換 SS2D 為學習 SD4",
    "mstart": "T4／M4／F4／W8",
    "mlut": "T4 查表壓縮",
    "mchoice": "開發集選出的新組合",
    "mvector": "向量 QAT",
    "mspatial": "關節距離加權 QAT",
    "mroll": "錯位加權 QAT",
}


def experiments():
    return [j.name[6:] for j in plan() if j.name.startswith("score-")]


def available():
    return [
        name
        for name in [*CONTROLS, *experiments()]
        if (SYSTEM / "scores" / name / "proof.json").is_file()
    ]


def exact():
    import numpy as np

    pair = ("ylut-mlut", "compact-table4")
    left, right = [
        read(SYSTEM / "detections" / tag / "proof.json") for tag in ("ylut", "compact")
    ]
    if left["boxes_sha256"] != right["boxes_sha256"] or left["qms"] != right["qms"]:
        raise ValueError("Compressed logistic changed detector output or weights")
    paths = [SYSTEM / "scores" / name for name in pair]
    with np.load(paths[0] / "outputs.npz") as a, np.load(paths[1] / "outputs.npz") as b:
        if set(a.files) != set(b.files):
            raise ValueError("Missing B1 output")
        for k in a.files:
            if a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]):
                raise ValueError(("Lookup storage changed an output", k))
    return {"boxes": left["boxes"], "outputs": True}


def paired():
    import numpy as np

    from .system_eval import scoring
    from .system_stats import DRAWS, SEED, draws_for, pack, statistic

    weighted = scoring()[1].weighted_ap
    observed, draws, digests = {}, {}, {}
    names = available()
    for name in ["reference", *names]:
        d, counts, observed[name], digests[name] = pack(name, weighted)
        if name == "reference":
            ids, gt = d["image_ids"], d["gt"]
        np.testing.assert_array_equal(ids, d["image_ids"])
        np.testing.assert_array_equal(gt, d["gt"])
        draws[name] = draws_for(name, d, counts, weighted, digests[name])
        print(name, observed[name], flush=True)

    def diff(a, b):
        return statistic(observed[a] - observed[b], draws[a] - draws[b])

    results = {
        "seed": SEED,
        "draws": DRAWS,
        "hashes": digests,
        "vs_ref": {n: diff(n, "reference") for n in names},
        "pairs": {
            a + " / " + b: diff(a, b) for a, b in PAIRS if a in names and b in names
        },
        "missing": sorted(set(experiments()) - set(names)),
    }
    if "ylut-mlut" in names:
        results["exact"] = exact()
    if results["missing"]:
        write(LAB / "partial.json", results, mutable=True)
        raise ValueError(("Missing official runs", results["missing"]))
    write(LAB / "paired.json", results)


def development(lines):
    records = []
    for tag, path in (("YOLO", Y), ("MambaPose", M)):
        if not (path / "sweep.json").exists():
            continue
        d = read(path / "sweep.json")
        lines.extend(
            [
                "",
                f"### {tag} 逐區比較",
                "",
                "人框 AP 與 MambaPose 開發 AP 越高越好。其他 YOLO 區域看綜合損失，越低越好。",
                "",
                "| 區域 | 指標 | 第一名 | W4 | LSQ4 | SD4 | 學習 SD4 | T4 | F4 | M4 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for zone, keys in d["groups"].items():
            metric = (
                "AP" if path == M else ("person_AP" if zone == "detect" else "loss")
            )
            values = {}
            for mode, key in keys.items():
                r = d["results"][key]
                value = r["loss"] if metric == "loss" else r["metrics"][metric]
                values[mode] = f"{value:.3f}"
                records.append(
                    [
                        tag,
                        zone,
                        mode,
                        key,
                        metric,
                        value,
                        *[
                            r["metrics"].get(q, "")
                            for q in ("person_AP", "ball_AP", "bat_AP", "mlb_F1", "AP")
                        ],
                    ]
                )
            title = {
                "backbone": "骨幹",
                "neck": "特徵融合",
                "detect": "人框",
                "pose": "球與球棒",
                "ss2d": "SS2D",
                "transformer": "Transformer",
            }[zone]
            cells = " | ".join(
                values.get(m, "—")
                for m in ("w4", "lsq4", "sd4", "lssd4", "t4", "f4", "m4")
            )
            lines.append(
                f"| {title} | {metric} | {d['order'][zone][0].upper()} | {cells} |"
            )
        lines += ["", f"各區首選合併為 `{d['mixed']}`。"]
        if path == M:
            lines += [
                "",
                f"排除已測及已排對照後，開發 AP 最高的新候選是 `{config('mchoice')}`。",
            ]
    write_csv(
        LAB / "development.csv",
        [
            "模型",
            "區域",
            "方法",
            "配置",
            "指標",
            "值",
            "人框 AP",
            "球 AP",
            "球棒 AP",
            "MLB F1",
            "姿態開發 AP",
        ],
        records,
    )
    if (Y / "local.json").exists():
        local = read(Y / "local.json")
        lines += [
            "",
            "### 單獨校準 YOLO 人框頭",
            "",
            "固定 6／4／6／6。每個數字都是 384 張訓練集留出影像上的人框 AP。按原圖與翻轉中較低的 AP 排序。",
            "",
            "| 校準範圍 | 原圖 | 翻轉 |",
            "|---|---:|---:|",
        ]
        for k in local["order"]:
            a, b = local["AP"][k]
            label = k.split("_")[2]
            label = {
                "t6": "原版",
                "azflat": "等權，兩者",
                "azgate": "門檻加權，兩者",
                "azroll": "錯位，兩者",
                "azequalcls": "等權，分類",
                "azgatecls": "門檻加權，分類",
                "azrolledcls": "錯位，分類",
                "azequalbox": "等權，框座標",
                "azgatebox": "門檻加權，框座標",
                "azrolledbox": "錯位，框座標",
            }[label]
            lines.append(f"| {label} | {a:.3f} | {b:.3f} |")
    if (Y / "bbat.json").exists():
        lines += [
            "",
            "### YOLO 球和球棒獨立評分",
            "",
            "BBAT 驗證集 683 張、MLB 測試集 408 張。",
            "",
            "| YOLO | 球 AP | 球棒 AP | MLB 球 F1 |",
            "|---|---:|---:|---:|",
        ]
        for name, r in read(Y / "bbat.json").items():
            lines.append(
                f"| {LABELS[name]} | {100 * r['bbat']['ball_ap']['AP50_95']:.3f} | {100 * r['bbat']['bat_ap']['AP50_95']:.3f} | {100 * r['mlb']['ball']['f1']:.3f} |"
            )


def tables(lines):
    lines += [
        "",
        "## 查表精度與儲存量",
        "",
        "INT8 敏感度測試把一組表值映射成 256 階，再還原到原定點單位。其他組維持原值，路徑索引固定。表內是相對原表的開發集分數差。真正的混合儲存另用分段 INT16 基準值和 INT8 差值，範圍超限的表保留 INT16，載入時逐項驗證。下列 bytes 只計所列查表的張量資料，無法代表整體 GPU 顯存或模型檔大小。",
    ]
    for model, root in (("YOLO", Y), ("MambaPose", M)):
        if not (root / "tables.json").exists():
            continue
        d = read(root / "tables.json")
        lines += [
            "",
            f"### {model}",
            "",
            f"登記查表共 {d['resident_before']:,} bytes，分段儲存後 {d['resident_after']:,} bytes。詳見[查表記錄]({root.name}/tables.json)。",
            "",
            "| 調成 8 位元的表 | 人框 AP 差 | 球 AP 差 | 球棒 AP 差 | 姿態開發 AP 差 |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, row in d["results"].items():
            if k == "int16":
                continue
            value = " | ".join(
                f"{row['delta'][m]:+.3f}" if m in row["delta"] else "—"
                for m in ("person_AP", "ball_AP", "bat_AP", "AP")
            )
            lines.append(f"| {k} | {value} |")


def report():
    LAB.mkdir(parents=True, exist_ok=True)
    start = read(SYSTEM / "reference.json")["scores"]["AP"]
    results = available()
    paired_path = LAB / "paired.json"
    stats = read(paired_path) if paired_path.exists() else {}
    lines = [
        "# 第 06 組量化方法比較",
        "",
        "[工作進度](STATUS.md) · [執行清單](jobs.csv) · [正式分數](scores.csv) · [逐區比較](development.csv) · [前輪報表](../system/index.html) · [方法](../../../docs/followup06.md)",
        "",
    ]
    if (LAB / "queue.json").is_file():
        state = read(LAB / "queue.json")
        done = sum(state["counts"].get(x, 0) for x in ("reused", "done"))
        lines += [
            f"{state['updated']}，{done} / {len(state['jobs'])} 項完成或已核對。{state['note']}。",
            "",
        ]
    lines += [
        f"## 完整系統 Pose AP，原版 {start:.3f}",
        "",
        f"本輪已完成 {len(results) - len(CONTROLS)} / {len(experiments())} 組，另列 {len(CONTROLS)} 組既有對照。每組使用 5,000 張 COCO val2017 影像，YOLO 人框門檻 0.25，逐人執行 MambaPose Joint4。相同 YOLO 直接沿用已核對的人框。QMS 大小為兩個模型檔的十進位 MB。所有新結果都先通過整數檢查。",
        "",
        "| YOLO | MambaPose | Pose AP | 與原版差 | F1 | 人框 | QMS MB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows = []
    source = sha(SYSTEM / "sources.json")
    for name in results:
        v = read(SYSTEM / "scores" / name / "proof.json")
        a, b = v["s16"], v["m04"]
        r = v["scores"]
        s = read(SYSTEM / "detections" / a / "proof.json")
        if (
            v["source"] != source
            or s["source"] != source
            or r["images"] != 5000
            or v["with_fp_opcode"]
            or s["with_fp_opcode"]
            or r["boxes"] != s["boxes"]
            or v["inputs"] != sha(SYSTEM / "crops" / a / "proof.json")
            or r["box_threshold"] != 0.25
            or v["batch"] != 1
            or s["batch"] != 1
            or v["joint_group"] != 4
            or name != a + "-" + b
        ):
            raise ValueError(("Unverified result", name))
        size = (v["bytes"] + s["bytes"]) / 1e6
        diff = r["AP"] - start
        ci = stats.get("vs_ref", {}).get(name, {}).get("AP", {}).get("CI95", ["", ""])
        rows.append(
            [
                name,
                "前輪" if name in CONTROLS else "本輪",
                LABELS[a],
                LABELS[b],
                r["AP"],
                diff,
                *ci,
                r["F1"],
                r["boxes"],
                size,
            ]
        )
        lines.append(
            f"| {LABELS[a]} | [{LABELS[b]}](../system/scores/{name}/proof.json) | {r['AP']:.3f} | {diff:+.3f} | {r['F1']:.3f} | {r['boxes']:,} | {size:.3f} |"
        )
    write_csv(
        LAB / "scores.csv",
        [
            "組合",
            "來源",
            "YOLO",
            "MambaPose",
            "Pose AP",
            "AP 差",
            "95% 下限",
            "95% 上限",
            "F1",
            "人框數",
            "QMS MB",
        ],
        rows,
    )
    if stats:
        lines += [
            "",
            "整數查表壓縮版逐張人框、關節位置、分數與選格已核對一致。",
            "",
            "### 同圖配對比較",
            "",
            "前者減後者。95% 區間來自 1,000 次按影像重抽樣，未校正多重比較。",
            "",
            "| 配對 | AP 差 | 95% 區間 |",
            "|---|---:|---|",
        ]
        for name, result in stats["pairs"].items():
            r = result["AP"]
            lo, hi = r["CI95"]
            lines.append(f"| {name} | {r['delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += [
        "",
        "## 開發集篩選",
        "",
        "YOLO 用 600 張 BBAT、256 張 MLB 與 384 張 COCO 開發圖。MambaPose 用 567 張圖的 1,461 個固定裁切。這兩種測試只用於比較候選。",
    ]
    development(lines)
    tables(lines)
    save_text(LAB / "RESULTS.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("report", "paired"))
    if p.parse_args().action == "paired":
        paired()
    report()
