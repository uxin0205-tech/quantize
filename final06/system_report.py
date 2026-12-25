"""Publish a single local reference, with separate tables for incompatible protocols."""

import json
from pathlib import Path

from .protocol import RUN, read, sha
from .queue import GOOD, WORDS
from .system_catalog import (
    DIAG,
    END,
    FIELDS,
    REF,
    entry,
    history,
    inventory,
    rel,
    save_text,
    write_csv,
)
from .system_plan import DETECTORS, HERE, POSES, plan


def measurements():
    baseline = read(HERE / "reference.json")
    sig = sha(HERE / "sources.json")
    if baseline["source"] != sig:
        raise ValueError("Mismatched reference")
    stats = {}
    for name in ("core", "paired"):
        if (HERE / (name + ".json")).exists():
            stats.update(read(HERE / (name + ".json")))
    ref = baseline["scores"]
    records = []
    for job in plan():
        if not job.name.startswith("score-") or not job.ready():
            continue
        path = job.outputs[0]
        x = read(path)
        det, m = x["s16"], x["m04"]
        v = x["scores"]
        if (
            job.name != f"score-{det}-{m}"
            or x["source"] != sig
            or x["batch"] != 1
            or x["joint_group"] != 4
            or x["with_fp_opcode"]
            or v["images"] != 5000
            or v["box_threshold"] != 0.25
            or x["matches"] != sha(path.parent / "s16-m04-matches.npz")
            or x["outputs"] != sha(path.parent / "outputs.npz")
            or x["machine"] != sha(path.parent / "machine.json")
            or x["inputs"] != sha(HERE / "crops" / det / "proof.json")
        ):
            raise ValueError(("Unverified 06 run", path))
        size = None
        if det != "reference":
            d = read(HERE / "detections" / det / "proof.json")
            if (
                d["with_fp_opcode"]
                or d["boxes"] != v["boxes"]
                or d["images"] != 5000
                or d["source"] != sig
            ):
                raise ValueError("Detector evidence missing")
            size = x["bytes"] + d["bytes"]
        bits, label = POSES[m]
        key = f"{det}-{m}"
        row = {
            "kind": DIAG if det == "reference" else END,
            "key": key,
            "s16": DETECTORS[det],
            "m04": label,
            "bits": bits,
            "file": rel(path),
            "qms": size,
            "interval": stats.get("vs_system", {})
            .get(key, {})
            .get("AP", {})
            .get("CI95"),
            "delta": v["AP"] - ref["AP"],
            "scores": v,
        }
        records.append(row)
    return ref, records, stats


def by_result(ref, records):
    yield entry(
        REF, "S16 單類與 M04 Joint4", "原始系統", HERE / "reference.json", pose=ref
    )
    for r in records:
        yield entry(
            r["kind"],
            r["s16"],
            r["key"] + " · " + r["m04"],
            HERE / r["file"],
            bits=r["bits"],
            pose=r["scores"],
        )


def scores_csv(ref, records):
    cols = [
        "評分方式",
        "設定",
        "S16",
        "M04",
        "M04 權重",
        "人框",
        "OKS NMS 後",
        "AP",
        "與官方差值",
        "AP 差下限",
        "AP 差上限",
        "AP50",
        "AP75",
        "AP_M",
        "AP_L",
        "AR",
        "F1",
        "手腕",
        "兩模型 QMS bytes",
        "證據",
    ]
    values = []
    for r in [
        {
            "kind": REF,
            "key": "system",
            "s16": "原始 S16",
            "m04": "Joint4",
            "bits": "原始參考",
            "scores": ref,
            "delta": 0,
            "file": "reference.json",
        },
        *records,
    ]:
        v = r["scores"]
        values.append(
            [r[k] for k in ("kind", "key", "s16", "m04", "bits")]
            + [
                v["boxes"],
                v["after_nms"],
                v["AP"],
                r["delta"],
                *(r.get("interval") or ["", ""]),
            ]
            + [v[k] for k in ("AP50", "AP75", "AP_M", "AP_L", "AR", "F1", "wrists")]
            + [r.get("qms") or "", r["file"]]
        )
    write_csv(HERE / "system.csv", cols, values)


def fmt_ci(v):
    return "—" if not v else f"[{v[0]:+.3f}, {v[1]:+.3f}]"


def video():
    if not (RUN / "pipeline.json").exists():
        return None
    p = read(RUN / "pipeline.json")
    d = read(RUN / "s16/video.json")
    if (
        p["file"] != sha(RUN / "video_06.json")
        or p["reference"] != d["reference"]
        or p["s16"] != d["chosen"]
        or p["frames"] != d["frames"]
    ):
        raise ValueError("Inconsistent video evidence")
    v = []
    for name, case in d["profiles"].items():
        if case["sha256"] != sha(RUN / "s16/video" / (name + ".json")):
            raise ValueError("Changed detector output")
        a = case["agreement"]
        v.append(
            [
                name,
                *[a[k]["agreement_F1"] for k in ("persons", "balls", "bats")],
                a["bats"]["predicted"],
                a["bats"]["reference"],
            ]
        )
    write_csv(
        HERE / "video.csv",
        [
            "S16",
            "人框一致性 F1",
            "球一致性 F1",
            "球棒一致性 F1",
            "球棒框",
            "原始球棒框",
        ],
        v,
    )
    return {"pose": p, "rows": v}


def report(ref, records, stats, old, files, q):
    full = [r for r in records if r["kind"] == END]
    diag = [r for r in records if r["kind"] == DIAG]
    lines = [
        "# 第 06 組系統量化結果",
        "",
        f"正式基準為 **Pose AP {ref['AP']:.3f}、F1 {ref['F1']:.3f}**。用最新本機 system 第 06 組保存的 Joint4 逐人預測，重新執行原評分程式，全部欄位一致。",
        "",
        f"已取得 **{len(full)}／20 組整數串接成績**、{len(diag)}／2 組固定人框診斷。完整系統以 COCO val2017 的 5,000 張影像重新產生人框，門檻固定為 0.25，逐張偵測、逐人估計 17 個關節。保留完整關節信心，套用原本的 OKS NMS。",
        "",
        "[互動查詢](index.html) · [正式分數 CSV](system.csv) · [新佇列](STATUS.md) · [封裝佇列](../STATUS.md) · [完整工作明細](jobs.csv) · [程式與權重雜湊](sources.json)",
        "",
        "## 正式 06 系統",
        "",
        "| S16 | M04 | 人框 | Pose AP | 與官方差值 | 95% 區間 | F1 | 兩模型 MB |",
        "|---|---|---:|---:|---:|---|---:|---:|",
        f"| [原始單類人框](reference.json) | Joint4 原始權重 | {ref['boxes']:,} | {ref['AP']:.3f} | — | — | {ref['F1']:.3f} | — |",
    ]
    for r in full:
        a = r["scores"]
        lines.append(
            f"| {r['s16']} | [{r['m04']} {r['bits']}]({r['file']}) | {a['boxes']:,} | {a['AP']:.3f} | {r['delta']:+.3f} | {fmt_ci(r['interval'])} | {a['F1']:.3f} | {r['qms'] / 1e6:.3f} |"
        )
    if not full:
        lines.extend(["", "整數串接尚無通過完整評分的結果。完成後按佇列順序填入。"])
    lines.extend(
        [
            "",
            "模型大小按兩份實際部署的 .qms 檔合計，1 MB 為 1,000,000 bytes。權重與推論採整數，影像幾何和離線評分沿用原系統。浮點基準只用於比較。",
            "",
            "## 分開看偵測與姿態的影響",
            "",
            "用 8 位元整數組合作為對照，分別替換 S16 精簡版與 M04 平衡版，再同時替換。交互作用等於同時替換的差值減去兩次單獨替換的差值。",
        ]
    )
    if "interaction" in stats:
        lines.extend(
            ["", "| 改動 | AP 差值 | 95% 區間 | F1 差值 |", "|---|---:|---|---:|"]
        )
        for k, t in {
            "s16_only": "只換 S16",
            "m04_only": "只換 M04",
            "combined": "兩者都換",
            "interaction": "交互作用",
        }.items():
            d = stats[k]
            lines.append(
                f"| {t} | {d['AP']['delta']:+.3f} | {fmt_ci(d['AP']['CI95'])} | {d['F1']['delta']:+.3f} |"
            )
    lines.extend(
        [
            "",
            "配對區間以影像為單位重抽 1,000 次，種子為 1213。保留沒有標註人物的影像。這些資料集先前已用於研究，區間未校正多重比較。",
        ]
    )
    if stats.get("method_effects"):
        lines.extend(
            [
                "",
                "### 固定 S16 精簡版的 M04 方法差異",
                "",
                "| 前者減後者 | AP 差值 | 95% 區間 |",
                "|---|---:|---|",
            ]
        )
        for k, v in stats["method_effects"].items():
            t = " 減去 ".join(POSES[i][1] for i in k.split(" minus "))
            lines.append(
                f"| {t} | {v['AP']['delta']:+.3f} | {fmt_ci(v['AP']['CI95'])} |"
            )
    lines.extend(
        [
            "",
            "## 固定官方 10,880 個人框，只改 M04",
            "",
            "這兩組沿用原始 S16 的人框和分數，適合判斷量化對關節的影響。",
        ]
    )
    for r in diag:
        lines.append(
            f"- [{r['m04']} {r['bits']}]({r['file']}) 的 AP 為 {r['scores']['AP']:.3f}，較原系統 {r['delta']:+.3f} 分，F1 為 {r['scores']['F1']:.3f}。"
        )
    if not diag:
        lines.append("兩組均已排程，等待逐人推論。")
    lines.extend(
        [
            "",
            "## 其他評分方式與先前實驗",
            "",
            f"[合併分數 CSV](scores.csv) 收錄 {len(old)} 筆先前比較紀錄與上方結果。[來源索引](sources.csv) 收錄 {len(files)} 份表格，涵蓋初篩、正式評估、消融、重抽、容量、延遲和跨資料集實驗。不同報表可能重複引用同一組模型。",
            "",
            "- [M04 獨立測試](../AP.md) 使用 104,125 個人框。8 位元 71.927 AP，平衡版 71.880 AP。與 70.941 的人框來源不同。",
            "- [S16 獨立測試](../s16/AP.md) 以 BBAT 683 張與 MLB 408 張評估。精簡版球 AP 51.001，MLB 球 F1 53.443。",
            "- [原始權重量化](../../../RESULTS.json) · [四區比較](../../../REGION_RESULTS.json) · [M04 部署表](../../../docs/m04-deployment.html) · [單區與訓練設定](../../../docs/final06.md)",
            "",
        ]
    )
    check = video()
    if check:
        p = check["pose"]
        lines.extend(
            [
                "## 影片輸出比對",
                "",
                f"[完整影片結果](../video_06.json) 使用 S16 `{p['s16']}` 與 M04 `{p['m04']}`（{POSES[p['m04']][0]}）。共 {p['frames']} 幀、{p['persons']:,} 人次。與原系統配對到 {p['matched_joints']:,} 個關節，距離中位數 {p['median_px']:.2f} 像素，90 百分位 {p['p90_px']:.2f} 像素。",
                "",
                "下表是和原系統的輸出一致性。影片缺少人工標註，不能把多出的球棒框直接視為誤報。[另測平衡版的 5 幀結果](preview.json) · [下載對照](video.csv)",
                "",
                "| S16 | 人框 F1 | 球 F1 | 球棒 F1 | 球棒框 | 原始球棒框 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, a, b, c, n, m in check["rows"]:
            lines.append(f"| {name} | {a:.3f} | {b:.3f} | {c:.3f} | {n} | {m} |")
        lines.append("")
    failed = [r["id"] for r in q["jobs"] if r["status"] in ("failed", "blocked")]
    if failed:
        lines.extend(["仍需檢查的工作有 " + "、".join(failed) + "。", ""])
    save_text(HERE / "RESULTS.md", "\n".join(lines))
    return check


def publish():
    q = read(HERE / "queue.json")
    ref, records, stats = measurements()
    files = inventory()
    old = list(history())
    combined = [*by_result(ref, records), *old]
    scores_csv(ref, records)
    write_csv(HERE / "scores.csv", FIELDS, combined)
    comparison = report(ref, records, stats, old, files, q)
    template = Path(__file__).with_name("system_view.html")
    if template.exists():
        data = {
            "baseline": ref,
            "records": records,
            "stats": stats,
            "history": old,
            "video": comparison,
            "files": files,
            "tasks": [[j["id"], WORDS[j["status"]]] for j in q["jobs"]],
            "time": q["updated"],
            "done": sum(j["status"] in GOOD for j in q["jobs"]),
        }
        save_text(
            HERE / "index.html",
            template.read_text().replace(
                "__DATA__",
                json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
                    "<", "\\u003c"
                ),
            ),
        )
    print(
        "System scores",
        len(records),
        "prior comparisons",
        len(old),
        "source tables",
        len(files),
        flush=True,
    )


if __name__ == "__main__":
    publish()
