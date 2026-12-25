"""Generate the offline report, machine-readable ledgers and local archive."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .overview_book import INTRO, export
from .overview_data import LAB, OUT, ROOT, RUN, SYSTEM, ensure, read, system_runs
from .overview_tables import PICKS, collect
from .protocol import sha
from .system_catalog import save_text, write_csv

FILES = [
    "system",
    "fixed-reference",
    "effects",
    "models",
    "bbat-mlb",
    "regions",
    "person",
    "qat",
    "epochs",
    "tables",
    "table-deltas",
    "external",
    "development",
    "video-detection",
    "video-pose",
    "joints",
    "history",
    "sources",
    "batches",
    "jobs",
    "all-pairs",
    "interaction",
]


def markdown(data, t):
    r = data["runs"]
    lines = [
        "# 第 06 組量化實驗總結",
        "",
        "[互動總表](index.html) · [列印版 PDF](summary.pdf) · [Excel 全部工作表](quantization-06.xlsx) · [完整串接 CSV](csv/system.csv) · [模型路徑與雜湊](csv/models.csv)",
        "",
        "## 如何選模型",
        "",
        "若要沿用現有影片程式，建議先看 **平衡版 S16 搭配 M04 6／4／6／7**。完整 AP 70.663，F1 89.481，兩個 QMS 合計 22.813 MB。相較本次 AP 最高的整數模型，少 4.548 MB，AP 低 0.072 分。若以 AP 為優先則選全 W8 的 S16 搭配同一個 M04。",
        "",
        "兩輪共有 43 組整數串接，另列原版與 2 組固定原框診斷。第一輪 20 組，第二輪 23 組。第二輪 74 項工作裡有 67 項新完成、7 項沿用。工作數包含封裝與驗證。",
        "",
        "| 選擇 | 組合 | Pose AP | 差原版 | 95% 配對區間 | F1 | QMS MB | 省下 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        "| 原始系統 | S16 ＋ M04 Joint4 | 70.941 | — | — | 89.592 | — | — |",
    ]
    for label, k in PICKS:
        v = r[k]
        lines.append(
            f"| {label} | [`{k}`](../system/scores/{k}/proof.json) | {v['AP']:.3f} | {v['dAP']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['F1']:.3f} | {v['bytes'] / 1e6:.3f} | {v['saving']:.2f}% |"
        )
    lines += [
        "",
        "分數差用未四捨五入的原值相減。表中大小為兩個 QMS 的實際 bytes 除以 1,000,000，節省比例相對雙 W8 的 31,137,597 bytes。這些數字只描述檔案，不能推估延遲或峰值顯存。19 MB 是整理資料時選的示例容量。",
        "",
        "### 沿用現有影片程式",
        "",
        "在工作區根目錄執行下列命令，可使用現成平衡版。執行時請指定未使用的輸出路徑。",
        "",
        "```bash",
        "python3 -B -m final06.run_video --s16 balanced --m04 w6467 --out runs/demo-balanced-06.json",
        "```",
        "",
        "模型檔案為 [S16](../../../release_final06/06-s16/models/balanced.qms) 和 [M04](../../../release_final06/06-m04/models/w6467.qms)。新實驗套件位於 [followup/models](../followup/models/)，由 B1 評估程式載入。影片程式只支援既有選項。這次整理未重跑影片。",
        "",
        "## 量化方法的影響",
        "",
        "S16 按骨幹、特徵融合、人框、球與球棒分成四區。M04 按骨幹、SS2D、Transformer、讀出頭分成四區。W4 用均勻格點，LSQ4 學習尺度，SD4 使用零和正負二次冪，LSSD4 再學習尺度。T4 以各區分布建立碼表，F4 根據特徵加權，M4 加入 SS2D 時間校正。",
        "",
        "### YOLO",
        "",
        "固定 M04 為 6／4／6／7。只換特徵融合區時，T4 的完整 Pose AP 是 70.561，F4 是 70.211，W4 是 67.781，LSQ4 是 67.487，SD4 是 66.019，LSSD4 是 62.598。T4 比 LSQ4 高 3.074 分，95% 配對區間為 [2.772, 3.701]。",
        "",
        "人框頭校準的主要風險在分類。只調分類的門檻加權法讓開發人框 AP 從 59.343 降到 35.745，只調框座標可保留 59.253。正式串接以等權框座標 70.600 最高，比未調整的 70.561 高 0.040 分，95% 區間 [−0.089, +0.326]，目前無法確認有穩定優勢。",
        "",
        "### MambaPose",
        "",
        "固定 YOLO 精簡版。M04 前三區同為 4 位元、讀出頭 8 位元時，LSQ4 為 66.653，SD4 為 57.629，T4 為 70.186。T4 比 LSQ4 高 3.533 分，95% 區間 [3.056, 3.854]。只讓 SS2D 用 SD4 可達 69.088。開發集單區測試也顯示骨幹對 SD4 最敏感。",
        "",
        "向量 QAT 從 T4／M4／F4／W8 的 70.214 升到 70.319，差 +0.105 分，95% 區間 [−0.084, +0.299]。關節距離加權 70.253 和錯位對照 70.267 未顯示穩定改善。19 MB 內的最高分組合為 70.320，和保留原精簡版 YOLO 的向量 QAT 差約 0.002 分，兩者模型大小只差 2 bytes。",
        "",
        "## INT16 查表與 INT8 差值",
        "",
        "實驗依各段真實取值範圍選擇區塊大小，使用 INT16 中心值與 INT8 差值。每張表載入時逐項驗證，範圍不合適或存不下更小時保留原格式。M04 的 tanh、注意力 exp、SS2D 掃描順序和 33 個 Softplus 節點都保留 INT16。",
        "",
        "| 登記查表 | 原始 bytes | 混合 bytes | 節省 bytes | 減少 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["YOLO", "MambaPose", "合計"]:
        rows = [z for z in t["查表儲存"]["rows"] if name == "合計" or z[0] == name]
        a, b = [sum(z[i] for z in rows) for i in (7, 8)]
        lines.append(
            f"| {name} | {a:,} | {b:,} | {a - b:,} | {100 * (1 - b / a):.2f}% |"
        )
    lines += [
        "",
        "兩版 10,750 個人框和逐人輸出完全一致，Pose AP 都是 70.186。這是常駐表張量節省，QMS 檔案不變。另有 256 階的有損敏感度試驗，請見[逐表影響](csv/table-deltas.csv)。矩陣輸入使用分組 INT8，必要狀態、查表與輸出使用 INT16，定點計算與累加可用 INT32 或 INT64。訓練、座標還原及評分可使用浮點。",
        "",
        "## 各項成績怎麼讀",
        "",
        "- **完整系統**使用本機 `system` 的 `6080a77` 版本。COCO val2017 共 5,000 張，S16 人框門檻 0.25，逐張偵測與逐人 Joint4 姿態，沿用原版 OKS NMS。用已保存的匹配資料重算 AP 及 F1，核對原始模型、實驗模型、輸出與核心指令檢查記錄。",
        "- **固定框**診斷用了原版 S16 的 10,880 個人框。舊 M04 獨立測試用 104,125 個外部人框，W8 為 71.927，兩種固定框成績都不列入完整串接排名。",
        "- **球與球棒**另以 BBAT 683 張和 MLB 408 張評估。精簡版相對 W8 的球 AP 為 51.001 對 51.054、球棒 AP 為 70.497 對 70.871、MLB 球 F1 為 53.443 對 55.684。平衡版缺少同條件球與球棒成績，無法用人體 AP 推定。",
        "- **影片比對**的 294 幀缺少人工標註。S16 精簡版加 M04 previous 共 1,222 人次，相對原系統的配對關節誤差中位數 1.08 px、P90 為 4.13 px。這是該組合的一致性。",
        "- **統計解讀**使用同一批影像、相同種子 1213 的 1,000 次配對重抽樣。曾反覆使用同一驗證集，含事後比較且未校正多重檢定。區間跨 0 表示方向不確定，不能推論兩法等效。",
        "",
        "## 完整資料索引",
        "",
        "| 表格 | 筆數 | 解讀 |",
        "|---|---:|---|",
    ]
    for f, (name, tab) in zip(FILES, t.items(), strict=True):
        lines.append(
            f"| [{name}](csv/{f}.csv) | {len(tab['rows']):,} | {INTRO[name]} |"
        )
    lines += [
        "",
        "[第一輪](../system/RESULTS.md) · [第二輪](../followup/RESULTS.md) · [實驗設計](../../../docs/followup06.md) · [原始設定](../system/sources.json) · [驗證結論](checks.json)",
    ]
    return "\n".join(lines) + "\n"


def build(refresh):
    OUT.mkdir(exist_ok=True)
    if refresh:
        data = system_runs()
        t = collect(data)
        for name, obj in [("audit", data), ("tables", t)]:
            save_text(
                OUT / (name + ".json"),
                json.dumps(obj, ensure_ascii=False, allow_nan=False),
            )
    else:
        data = read(OUT / "audit.json")
        t = read(OUT / "tables.json")
    ensure(len(t) == len(FILES) and all(v in INTRO for v in t), "Table coverage")
    (OUT / "csv").mkdir(exist_ok=True)
    for file, tab in zip(FILES, t.values(), strict=True):
        write_csv(OUT / "csv" / (file + ".csv"), tab["headers"], tab["rows"])
    export(OUT / "quantization-06.xlsx", data, t)
    save_text(OUT / "REPORT.md", markdown(data, t))
    checks = {
        "version": read(SYSTEM / "sources.json")["base"]["commit"],
        "finished": read(LAB / "queue.json")["updated"],
        "jobs": t["佇列"]["rows"],
        "replayed_AP_F1": len(data["runs"]),
        "full": sum(1 for r in data["runs"].values() if r["bytes"]),
        "verified_S16": len(data["y"]),
        "verified_M04": len(data["m"]),
        "per_joint": len(data["joints"]),
        "paired_resamples": 1000,
        "exact_tables": data["exact"],
        "historical_sheets": len(t["來源索引"]["rows"]),
        "historical_rows": sum(v[1] for v in t["來源索引"]["rows"]),
        "new_gpu_runs": 0,
    }
    save_text(OUT / "checks.json", json.dumps(checks, ensure_ascii=False, indent=2))
    active = {k: v for k, v in data.items() if k not in ("all_pairs", "joints")}
    active["sheets"] = {
        key: v
        for key, v in t.items()
        if key not in ("全部配對", "工作明細", "關節分數", "訓練曲線")
    }
    active["about"] = INTRO
    active["files"] = dict(zip(t, FILES, strict=True))
    html = Path(__file__).with_name("overview.html").read_text()
    save_text(
        OUT / "index.html",
        html.replace(
            "__MEASURED__",
            json.dumps(
                active, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", "\\u003c"),
        ),
    )
    print(checks)


def archive():
    # Keep model files and personally identifying image outputs outside the report.
    paths = [
        OUT / k
        for k in (
            "index.html",
            "REPORT.md",
            "summary.pdf",
            "quantization-06.xlsx",
            "audit.json",
            "tables.json",
            "checks.json",
        )
    ]
    paths += sorted((OUT / "csv").glob("*.csv"))
    paths += [ROOT / v[3] for v in read(OUT / "tables.json")["來源索引"]["rows"]]
    paths += [
        ROOT / "REGION_RESULTS.json",
        ROOT / "RESULTS.json",
        SYSTEM / "sources.json",
        SYSTEM / "reference.json",
        SYSTEM / "paired.json",
        LAB / "paired.json",
        RUN / "pipeline.json",
        RUN / "s16/formal.json",
        LAB / "s16/bbat.json",
        RUN / "s16/video.json",
        RUN / "m04/study/video.json",
        LAB / "m04/tables.json",
        LAB / "s16/tables.json",
    ]
    for d in (RUN, RUN / "aligned", SYSTEM, LAB):
        paths.append(d / "queue.json")
    for directory in sorted((SYSTEM / "scores").iterdir()):
        paths.extend(
            [
                directory / "s16-m04-scores.json",
                directory / "s16-m04-joints.csv",
                directory / "s16-m04-images.csv",
                directory / "s16-m04-matches.npz",
            ]
        )
        if (directory / "proof.json").is_file():
            paths.append(directory / "proof.json")
    paths += sorted((SYSTEM / "detections").glob("*/proof.json")) + sorted(
        (SYSTEM / "resampling").glob("*.npy")
    )
    paths += sorted((LAB / "models").glob("*/model.json"))
    paths += [
        SYSTEM / "RESULTS.md",
        LAB / "RESULTS.md",
        ROOT / "docs/followup06.md",
        RUN / "AP.md",
        RUN / "s16/AP.md",
    ]
    paths = list(dict.fromkeys(paths))
    with ZipFile(OUT / "quantization-06.zip", "w", compression=ZIP_DEFLATED) as z:
        lines = []
        for p in paths:
            ensure(p.is_file() and p.stat().st_size, p)
            k = str(p.relative_to(ROOT))
            z.write(p, k)
            lines.append(sha(p) + "  " + k)
        z.writestr("SHA256SUMS", "\n".join(lines) + "\n")
        z.writestr(
            "README.txt",
            "請先開啟 runs/final06/overview/index.html，或直接看同目錄的 summary.pdf 與 quantization-06.xlsx。\n內含分數、統計、配對紀錄與原表。模型權重、影像、影片和逐人輸出留在原專案。部分來源連結需在原專案開啟。\n",
        )
    print(len(paths), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("build", "render", "archive"), nargs="?", default="build"
    )
    action = p.parse_args().action
    if action == "archive":
        archive()
    else:
        build(action == "build")
