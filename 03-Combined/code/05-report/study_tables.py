"""Assemble the four topic sections and attach the matching raw sources."""

import csv
import hashlib
import statistics as st

from .protocol import ROOT, read, sha
from .results_summary import HERE, PREVIOUS, SITE, build, check, rows
from .site_plan import ARMS
from .study_appendix import EVIDENCE, JOINT_FILES, tables
from .study_audit import DEST

R = HERE.parent
T = SITE.parent
O = R / "overview"
DOC = ROOT / "docs"
TOPICS = ("YOLO", "MambaPose", "合併討論", "創新驗證")


def publish_bytes(path):
    """Remove home-directory prefixes from historical console commands."""
    return path.read_bytes().replace((str(ROOT.parent) + "/").encode(), b"~/")


def files():
    # Keep original evidence paths stable. The archive includes the smaller result tables.
    docs = sorted(p for p in DOC.iterdir() if p.suffix in (".csv", ".md"))
    core = [
        ROOT / "RESULTS.json",
        ROOT / "REGION_RESULTS.json",
        R / "AP.csv",
        R / "AP.md",
        R / "s16/AP.md",
        R / "s16/formal.json",
        R / "s16/reduction.json",
        R / "source.json",
        HERE / "sources.json",
        HERE / "reference.json",
        T / "summary/paired.json",
        T / "cell_change/effects.csv",
        T / "cell_change/matched/effects.csv",
        SITE / "diagnostic_effects.json",
        SITE / "effects.json",
        R / "aligned/queue.json",
        R / "queue.json",
    ]
    for folder in [O / "csv", R / "next", HERE, R / "followup", T, PREVIOUS, SITE]:
        for p in sorted(folder.iterdir()):
            if p.is_file() and (
                p.suffix == ".csv"
                or p.name
                in (
                    "plan.json",
                    "queue.json",
                    "RESULTS.md",
                    "effects.md",
                    "video.json",
                    "transfer.json",
                    "Y.json",
                    "M.json",
                )
            ):
                core.append(p)
    core.extend(sorted((PREVIOUS / "baseball").glob("*.json")))
    core.extend(ROOT / v["來源"] for v in rows(O / "csv/qat.csv"))
    for directory in (R / "s16/training", SITE / "training"):
        core.extend(sorted(directory.glob("*.json")))
    for directory in (PREVIOUS, SITE, SITE / "first-attempt"):
        core.extend(
            directory / name for name in ("STATUS.md", "queue.json", "worker.log")
        )
    core.extend(sorted((SITE / "first-attempt/logs").glob("pack-*.log")))
    core.extend(sorted((SITE / "diagnostics").glob("*.json")))
    for name in read(DEST / "audit.json")["verification"]:
        if name != "reference":
            core.append(HERE / "scores" / name / "proof.json")
    core.extend(sorted((HERE / "detections").glob("*/proof.json")))
    for p in dict.fromkeys(docs + core + EVIDENCE):
        name = str(p.relative_to(ROOT))
        if (
            p.name.startswith("s16")
            and p not in JOINT_FILES
            or p.name.startswith("adaptive-s16")
            or "final06/s16/" in name
            or "/baseball/" in name
            or "/detections/" in name
        ):
            topic = 0
        elif (
            p.name.startswith(("m04", "adaptive-m04"))
            or p in JOINT_FILES
            or p.parent == R
            and p.stem == "AP"
            or "/m04/" in name
            or "/aligned/layers/" in name
        ):
            topic = 1
        elif (
            "sites/" in name
            or "coordinates/" in name
            or p.name == "coordinates06.md"
            or p in EVIDENCE
            or "cell_change" in name
            or p.name
            in {
                "effects.csv",
                "paired.json",
                "lut-reserve06.md",
                "swap.csv",
                "sites06.md",
                "Y.json",
                "M.json",
            }
        ):
            topic = 3
        else:
            topic = 2
        count = None
        if p.suffix == ".csv":
            with p.open(encoding="utf-8-sig", newline="") as h:
                count = sum(1 for _ in csv.reader(h)) - 1
        yield [
            TOPICS[topic],
            p.name,
            count,
            name,
            sha(p),
            hashlib.sha256(publish_bytes(p)).hexdigest(),
        ]


def make():
    data = build()
    audit = read(DEST / "audit.json")
    runs = data["runs"]
    check(
        audit["system"] == sha(HERE / "sources.json")
        and audit["study"] == sha(SITE / "effects.json")
        and audit["verification"] == {n: r["match"] for n, r in runs.items()},
        "rerun study_audit",
    )
    models = {(r[0], r[1]): r for r in audit["models"]}
    for m in models.values():
        check(sha(ROOT / m[5]) == m[6], m[:2])
    book, notes, group = {}, {}, {}
    old = read(O / "tables.json")
    first = read(ROOT / "RESULTS.json")
    original = data["tables"]

    def tab(i, k, headers, raw, note):
        values = list(raw)
        h = headers.split("|") if isinstance(headers, str) else headers
        check(k not in book and values and all(len(r) == len(h) for r in values), k)
        book[k] = {"headers": h, "rows": values}
        notes[k] = note
        group[k] = i

    def use(i, k, source=None, include=None, rename=None, note=None):
        t = (old if source == "old" else original)[k]
        tab(
            i,
            rename or k,
            t["headers"],
            [v for v in t["rows"] if not include or include(v)],
            note or data["intro"][k],
        )

    for i, title in enumerate(TOPICS[:2]):
        tag = ["s16", "m04"][i]
        src = first[tag]
        if not i:
            tab(
                0,
                "Y 原始 PTQ",
                "配置|BBAT 開發球 AP|球 F1|球棒 AP|端點命中|模型 bytes",
                (
                    [
                        k,
                        v["ball"]["AP"],
                        v["ball"]["F1"],
                        v["bat"]["AP"],
                        v["endpoints"]["point10"],
                        src["storage"].get(k, {}).get("model_bytes"),
                    ]
                    for k, v in src["dev"].items()
                ),
                "早期自由分組，600 張開發影像。三組 shuffle 保留各張量位元分布。",
            )
        else:
            tab(
                1,
                "M 原始 PTQ",
                "配置|開發 AP|AP50|AP75|模型 bytes",
                (
                    [
                        k,
                        v["AP"],
                        v["AP50"],
                        v["AP75"],
                        src["storage"].get(k, {}).get("model_bytes"),
                    ]
                    for k, v in src["dev"].items()
                ),
                "567 張影像，1,461 個標註框。固定同一批裁切比較 PTQ。",
            )
            tab(
                1,
                "M SS2D 狀態",
                "掃描設定|開發 AP|飽和次數|更新數",
                (
                    [k, v["AP"], v["saturations"], v["updates"]]
                    for k, v in src["scan_dev"].items()
                ),
                "固定早期 mix30 權重，只改掃描的狀態尺度與 E-1 係數表。",
            )
        prefix = "Y " if not i else "M "
        use(
            i,
            "歷史成績",
            "old",
            lambda v, key=tag: v[0].startswith(key.upper()),
            prefix + "歷史",
            "早期不同實驗重用同一基準。每列是一次引用，不能當成獨立實驗。早期 YOLO 人框頭和第 06 組分開解讀，M04 使用固定外部框。",
        )
        use(
            i,
            "開發初篩",
            "old",
            lambda v, key=title: v[0] == key,
            prefix + "初篩",
            "原始開發分數，依每個區域各自的指標排序。",
        )
        use(
            i,
            "逐區比較",
            "old",
            lambda v, key=title: v[0] == key,
            prefix + "逐區",
            "固定其餘區域逐區測試。loss 越低越好，AP 越高越好。",
        )
        use(i, title, rename=prefix + "同位元")
        if not i:
            use(0, "前期人框校準", rename="Y 人框校準")
            base = old["球與球棒"]
            ballrows = [r[:-1] for r in base["rows"]]
            for p in sorted((PREVIOUS / "baseball").glob("*.json")):
                item = read(p)
                b = item["bbat"]
                mlb = item["mlb"]["ball"]
                row = [
                    p.stem,
                    "平衡版" if p.stem == "balanced" else p.stem[1:].upper(),
                    item["key"],
                    100 * b["ball_ap"]["AP50_95"],
                    100 * b["bat_ap"]["AP50_95"],
                    100 * mlb["f1"],
                    mlb["tp"],
                    mlb["false_positive"],
                    mlb["miss"],
                    100 * b["ball"]["f1"],
                    100 * b["bat"]["f1"],
                ]
                ballrows.append(row)
            tab(
                0,
                "Y 球與球棒",
                base["headers"][:-1],
                ballrows,
                "單類版。BBAT 683 張，MLB 408 張。部分球類頭只做偵測實驗，沒有完整姿態串接。",
            )
        else:
            use(1, "前期固定外框", rename="M 外部人框")
            use(1, "前期固定原框", rename="M 原版人框")
            use(1, "前期倍率訓練", rename="M 前期 QAT")
            combined = list(rows(DOC / "m04-combined-scores.csv"))
            tab(
                1,
                "M 輸入和特徵",
                "版本|權重 bytes|矩陣輸入 bytes|跨層 bytes|固定外框 AP|開發 AP|保留 AP|單人 ms|GPU 矩陣 bytes",
                (
                    [
                        r["name"],
                        *[
                            int(r[k])
                            for k in ("model_bytes", "input_bytes", "boundary_bytes")
                        ],
                        *[
                            float(r[k])
                            for k in ("AP", "dev_AP", "holdout_AP", "batch1_ms")
                        ],
                        int(r["resident_bytes"]),
                    ]
                    for r in combined
                ),
                "M04 舊版單模型。各次輸入與邊界資料量加總和常駐大小分開列。時間限相同單人推論環境。",
            )
            for k in ["三種子訓練", "三種子平均", "訓練曲線"]:
                use(1, k, rename=prefix + k)
        vary = "w6467" if not i else "compact"
        select = [r for r in runs.values() if r["m04" if not i else "s16"] == vary]
        key = "s16" if not i else "m04"
        tab(
            i,
            prefix + "固定另一側",
            "模型 ID|分區位元|配置|單模型 MB|人框數|人框 AP|球 AP|球棒 AP|MLB 球 F1|Pose AP|姿態 F1|手腕 PCK|串接 MB|組合 ID",
            (
                [
                    r[key],
                    *models[title if i == 0 else "M04", r[key]][2:4],
                    models[title if i == 0 else "M04", r[key]][4] / 1e6,
                    r["boxes"],
                    r["person"],
                    *r["ball"],
                    r["AP"],
                    r["F1"],
                    r["wrists"],
                    r["mb"],
                    r["id"],
                ]
                for r in select
            ),
            (
                "固定 M04 為 w6467，只換 YOLO。"
                if not i
                else "固定 compact 的 10,750 個人框，只換 M04。"
            )
            + "兩側共用 compact-w6467 一列。",
        )
    use(2, "代表配置", rename="系統 代表配置")
    use(2, "完整串接", rename="系統 完整串接")
    tab(
        2,
        "系統 模型檔",
        "模型|ID|權重位元|配置|QMS bytes|專案路徑|檔案 SHA256|含浮點指令的核心數",
        audit["models"],
        "以正式評分檔對應實際權重雜湊。壓縮對照重用同份權重，執行方式不同。",
    )
    interact = []
    for a in rows(T / "interaction.csv"):
        start = [a[k] for k in ("y0", "y1", "m0", "m1")]
        nums = [float(a[k]) for k in list(a)[4:]]
        xy = [runs[a[y] + "-" + a[m]]["AP"] for y in ("y0", "y1") for m in ("m0", "m1")]
        check(
            xy == nums[:4] and abs(xy[3] - xy[2] - xy[1] + xy[0] - nums[-3]) < 1e-9,
            "interaction",
        )
        interact.append(start + nums)
    tab(
        2,
        "系統 交互作用",
        "YOLO A|YOLO B|M04 A|M04 B|AA|AB|BA|BB|只換 Y|Y 下限|Y 上限|只換 M|M 下限|M 上限|都換|合計下限|合計上限|交互作用|交互下限|交互上限",
        interact,
        "第一碼是 YOLO，第二碼是 M04。交互作用為 BB − AB − BA + AA。配對重抽 1,000 次，探索性 95% 區間。",
    )
    use(2, "QAT 轉移", rename="系統 QAT 轉移")
    use(2, "影片", rename="系統 影片")
    tab(
        2,
        "系統 多人畫面",
        "組合|人數|影像|標註人|TP|FP|FN|手臂標註|命中|手臂 PCK|命中差|漏人差|誤報差",
        (
            [
                v["pair"],
                v["persons"],
                *[
                    int(v[k])
                    for k in (
                        "images",
                        "GT",
                        "TP",
                        "FP",
                        "FN",
                        "arms_labelled",
                        "arms_hit",
                    )
                ],
                float(v["arms_PCK"]) if v["arms_PCK"] else None,
                *[int(v[k]) for k in ("delta_arms_hit", "delta_FN", "delta_FP")],
            ]
            for v in rows(R / "next/arms-by-people.csv")
        ),
        "前兩輪按標註人數拆分。0 人影像保留以統計誤報，手臂分數含漏檢。",
    )
    for k in [
        "配對差異",
        "選格診斷",
        "改選格與同格",
        "新方法對照",
        "前期查表儲存",
        "前期查表敏感度",
    ]:
        use(3, k, rename="驗證 " + k.removeprefix("前期"))
    summary = []
    for method, name in ARMS.items():
        m = [v for v in data["final"]["models"] if v["method"] == method]
        e = audit["exploratory"][method]
        values = [
            st.mean(v[k] for v in m)
            for k in ("AP", "F1", "wrists", "different_pct", "median_px", "p90_px")
        ]
        check(
            abs(values[0] - runs["compact-parent"]["AP"] - e["AP"]["difference"])
            < 1e-8,
            method,
        )
        summary.append(
            [
                name,
                *values,
                st.stdev(v["AP"] for v in m),
                *e["seed_AP_deltas"],
                e["AP"]["difference"],
                *e["AP"]["CI95"],
            ]
        )
    tab(
        3,
        "驗證 三種子增益",
        "方法|Pose AP|姿態 F1|手腕 PCK|選格不同 %|中位 px|P90 px|AP 標準差|1221 增益|1222 增益|1223 增益|平均 AP 差|95% 下限|95% 上限",
        summary,
        "新增事後比較。相對 68.134 的平均增益，10,000 次逐圖配對重抽。座標與 W8 比，區間只反映固定模型的影像變異。",
    )
    contrasts = book["驗證 配對差異"]["rows"]
    for v in book["驗證 新方法對照"]["rows"]:
        contrasts.append(
            [
                "三種子主比較",
                "回歸座標距離 − " + v[0],
                v[4],
                None,
                None,
                v[6],
                v[7],
                10000,
            ]
        )
    for v in summary:
        contrasts.append(
            ["三種子探索", v[0] + " − 訓練前", v[11], v[12], v[13], None, None, 10000]
        )
    notes["驗證 配對差異"] = (
        "分布與跨組修正、三種子加權實驗各有四項主比較，各自使用 98.75% 區間。另列探索性 95% 區間。"
    )
    for v in book["系統 完整串接"]["rows"]:
        v[16] = v[16].replace("本輪・", "第三輪・")
    job_table = old["工作明細"]["rows"][:]
    counts = old["佇列"]["rows"][:]
    for name, folder in [("第三輪消融", PREVIOUS), ("第四輪三種子", SITE)]:
        q = read(folder / "queue.json")
        check(not q["running"] and set(q["counts"]) == {"reused", "done"}, name)
        counts.append(
            [
                name,
                len(q["jobs"]),
                q["counts"]["done"],
                q["counts"]["reused"],
                q["started"],
                q["updated"],
                str((folder / "queue.json").relative_to(ROOT)),
            ]
        )
        for j in q["jobs"]:
            job_table.append(
                [
                    name,
                    j["id"],
                    j["model"],
                    "完成" if j["status"] == "done" else "沿用",
                    j.get("start"),
                    j.get("end"),
                    j["command"],
                    " | ".join(j["outputs"]),
                ]
            )
    for key, values in (("佇列", counts), ("工作明細", job_table)):
        tab(
            4,
            "紀錄 " + key,
            old[key]["headers"],
            values,
            "每批按最後一輪執行紀錄統計，含沿用與復用。不能將工作數視為獨立實驗數。第四輪首次封裝失敗的紀錄另存。",
        )
    tables(book, tab)
    source = list(files())
    digest = {s[3]: s[4] for s in source}
    for row in old["來源索引"]["rows"]:
        check(digest[row[3]] == row[4], row[3])
    tab(
        4,
        "紀錄 證據索引",
        "主題|檔名|CSV 筆數|專案路徑|SHA256|公開 SHA256",
        source,
        "SHA256 對應本機原件。公開 SHA256 對應 ZIP 內將家目錄前綴換為 ~/ 的檔案。",
    )
    book = dict(sorted(book.items(), key=lambda item: group[item[0]]))
    return data, book, notes, group
