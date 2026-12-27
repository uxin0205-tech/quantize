"""Assemble one verifiable data bundle. Keep the original audit and omit all model bytes."""

import csv
import hashlib
import io
from datetime import datetime
from pathlib import PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from final06.protocol import read, sha

from .control import OUT
from .estimate import ROOT
from .materials import ARCHIVE, BASE, legacy
from .share import DATA, SHARE, C, M, Y, save_table
from .workbook import BOOK

TARGET = BASE / "study.zip"


def checksum(b):
    return hashlib.sha256(b).hexdigest()


def attempts():
    """The trial table describes the last process. Keep older attempts separate."""
    rows = []
    for f in sorted((OUT / "tasks").glob("*.json")):
        events = read(f)["attempts"]
        for i, e in enumerate(events, 1):
            path = f.parent / e["log"]
            state = e["state"]
            if state == "running":
                if i == len(events):
                    raise ValueError(("Live GPU attempt", f))
                state = "interrupted_before_retry"
            rows.append(
                {
                    "task": f.stem,
                    "index": i,
                    "state": state,
                    "last_for_task": i == len(events),
                    "env": e["env"],
                    "limit_mib": e.get("limit"),
                    "started": e["start"],
                    "last_observed": e.get("end", e.get("last")),
                    "seconds_recorded": e.get("elapsed"),
                    "log_sha256": sha(path) if path.is_file() else None,
                }
            )
    save_table(DATA / "attempts.csv", sorted(rows, key=lambda r: r["started"]))
    return rows


def inventory(z):
    seen = set()
    for line in z.read("SHA256SUMS").decode().splitlines():
        h, f = line.split("  ")
        if (
            f in seen
            or checksum(z.read(f)) != h
            or ".." in PurePosixPath(f).parts
            or f.startswith("/")
        ):
            raise ValueError(("Damaged archive", f))
        seen.add(f)
    if len(seen) + 1 != len(z.namelist()) or seen != set(z.namelist()) - {"SHA256SUMS"}:
        raise ValueError("Missing or repeated archive entry")
    return seen


def include_stage1():
    legacy()
    files = {}
    with ZipFile(ARCHIVE) as old:
        for file in inventory(old):
            new = file
            if file == "README.md":
                new = f"{C}/stage1/README.md"
            elif file.startswith(C + "/checks/"):
                new = file.replace("/checks/", "/stage1/checks/")
            files[new] = old.read(file)
    return files


def details():
    for k in ("paired-side-images", "paired-side-draws"):
        yield f"{M}/audit/{k}.csv", ROOT / (k + ".csv")
    for region, name in ((Y, "yolo"), (M, "mamba")):
        yield f"{region}/audit/official-oks-draws.csv", ROOT / (name + "-oks-draws.csv")
    for key in (
        "yolo",
        "person",
        "baseball",
        "mamba",
        "external",
        "combined",
        "coverage-yolo",
        "coverage-mamba",
        "calibration",
    ):
        dest = (
            Y
            if key in ("yolo", "person", "baseball", "coverage-yolo", "calibration")
            else (C if key == "combined" else M)
        )
        yield f"{dest}/audit/{key}.json", ROOT / (key + ".json")
    for name in (
        "paired-draws",
        "seed-draws",
        "starting-draws",
        "allocation-draws",
        "pairwise",
        "maximum",
        "calibration-draws",
        "local-layers",
    ):
        category = Y if name in ("calibration-draws", "local-layers") else C
        yield f"{category}/audit/{name}.csv", ROOT / (name + ".csv")
    for category, area in ((Y, "neck"), (M, "pose")):
        for name in ("pilot", "audit"):
            yield f"{category}/audit/{name}.json", OUT / area / (name + ".json")
    for item in (
        "storage/all-bindings.csv",
        "instructions/kernels.csv",
        "instructions/coverage.csv",
        "receipts.json",
        "pose/protocol.json",
    ):
        yield f"{C}/audit/" + item, OUT / item
    for name in (
        "PROTOCOL",
        "POSE",
        "EXTERNAL",
        "SIDES",
        "CALIBRATION",
        "DIAGNOSTICS",
        "TRANSITIONS",
        "THRESHOLDS",
        "BANDS",
        "STARTS",
        "hardware/PORTS",
        "hardware/SHAPES",
        "hardware/SHIFT",
        "hardware/MATCHED",
    ):
        yield f"{C}/design/" + name + ".md", OUT.parents[2] / "study27" / (name + ".md")


def description(summary):
    return f"""# YOLO × MambaPose 實驗資料包

先開啟 study.xlsx。完整程式、PDF 與可離線切換對照組的 index.html 位於 [專案首頁](https://github.com/uxin0205-tech/quantize)。

system 6080a77，COCO val2017 全部 5,000 張。以原系統 Pose AP 70.941 為基準，採 B1、Joint4 和 0.25 門檻。各檔以 UTF-8 儲存，CSV 含 BOM。容量採十進位 MB。AP、F1、PCK 採百分制，差值為點數。

| 分類 | 內容 |
|---|---|
| 01-YOLO | 融合區訓練、人框與球類、原始及修正校正、逐層誤差 |
| 02-MambaPose | 區域格寬、不同的訓練對照、OCHuman 遮擋測試 |
| 03-Combined | 雙模型、量化位元、訓練摘要、查表、硬體與工作紀錄 |

## 建議閱讀順序

- 從 YOLO 和 MambaPose 各自的 1227/development.csv 固定三個分區、切換第四區。同模型的 method-key.csv 解釋代碼與實際位元。region-tests.csv 保留不同起點的單區比較，請依 design、zone、fixed 分組查看。
- weight-matrices.csv 和 weight-regions.csv 記錄 216 個矩陣與分區統計。weight-histogram.csv 是組內 RMS 標準化直方圖。03-Combined/checks/screening.csv 是不同誤差與單區實測排序的比對。03-Combined/checks/path-pairs.csv 另列固定模型的 25 項探索性配對對照。
- 03-Combined/checks/AP.csv 有 {summary["unique_pose_evaluations"]} 筆 COCO 評分，含原系統、固定原版人框兩筆與整數串接。QAT.csv 有 {summary["training_rows"]} 筆主要訓練。舊版第一階段的三份同名表保存在 stage1/checks，請勿重複相加。
- 03-Combined/1227/systems.csv 提供模型位元、大小、各指標與檔案摘要。families.csv 將三種子實驗取平均。pairs.csv 的 24 個位置共用 20 個不同配對。03-Combined/audit/pairwise.csv 只列上三角，反向比較時差值改號、區間取負並對調端點。
- 03-Combined/1227/contrasts.csv 的 primary 欄標記 12 個主要比較。draw_column 是 audit/paired-draws.csv 的同名欄，0 為原始差值，其餘 10,000 列為按影像配對重抽的結果。交互作用依兩次替換的差中之差計算。影像區間不涵蓋重訓變異。
- 03-Combined/audit/seed-draws.csv 保存每個種子的配對差異。seed-sensitivity.csv 另以三個實測種子等機率、有放回各取三次，逐一列舉 27 種順序和相同的 10,000 組影像抽樣。這只檢查結論對三次訓練比重的敏感度，不能視為 27 次新訓練或未來重訓的保證。
- 01-YOLO/1227/calibration-differences.csv 是獨立的校正補測，另有 audit/calibration-draws.csv。OCHuman 的 {summary["external_pose_scores"]} 筆結果見 02-MambaPose/1227/ochuman.csv，不能混入 COCO 排名。固定標註框是診斷。另有 paired-sides.csv 比較同一人的可見側與遮擋側。paired-side-counts.csv 提供每個種子的交叉命中數。audit/paired-side-images.csv 是逐圖配對數與各側淨命中增量，抽樣使用種子 1213。
- 兩個模型的 1227/thresholds.csv 分解姿態去重前達標人數的變化。1227/oks-bands.csv 使用去重後的正式 AP，將 10 個門檻分成兩組。audit/official-oks-draws.csv 保留原估計與 10,000 組配對影像的增益。03-Combined/1227/oks-ap.csv 包含全部 181 份 COCO 評分的逐門檻 AP。
- 03-Combined/1227/rom-widths.csv 是窄欄位方案，shapes.csv 是 77 組共用區段的大小。shift.csv 另以相同欄位對照右移、翻轉與兩者合用，其中兩個對照也在前一份表裡。指定版仍是 145,443 B。pipeline.csv、ports.csv、width.csv、shape-rtl.csv、shift-rtl.csv 分別呈現延遲、多埠、小表、共用電路與右移的成本。matched.csv 另列固定基準和索引使用相同記憶體後的補測。部分表格含對照資料，請勿把各表列數相加當成獨立實驗數。
- 03-Combined/1227/starting-points.csv 比較量化起點與補訓差距，audit/starting-draws.csv 含原始與 10,000 次抽樣的各模型 AP。
- 03-Combined/1227/allocation.csv 固定 18 至 19 MB 容量範圍，比較從精簡版往下壓 YOLO 或 MambaPose。audit/allocation-draws.csv 第一列數據為各方法減 yfour-w6467 的 AP，另有 10,000 組配對差值。原有 19 組和新增 9 組分開計算共同 95% 區間。
- 03-Combined/1227/jobs.csv 與 calibration-jobs.csv 分開記錄 {summary["new_jobs"]} 步及 {summary["supplementary_jobs"]} 步。attempts.csv 包含短測與重試。遇到外部結束訊號，最後一次心跳只代表已知時間下界。
- 03-Combined/audit/storage 和 instructions 提供權重身分與自訂 Triton 核心摘要。供應商函式不在反組譯範圍內。公開版沒有權重、影像、逐人預測或主機路徑。

在解壓縮目錄執行 `sha256sum -c SHA256SUMS` 可核對每個檔案。"""


def collect():
    summary = read(BASE / "validation.json")
    status = read(DATA / "status.json")
    if (
        not status["complete"]
        or summary["unique_pose_evaluations"] != 181
        or summary["new_jobs"] != 215
        or summary["supplementary_jobs"] != 14
        or summary["first_stage_archive"] != sha(ARCHIVE)
    ):
        raise ValueError("This bundle requires all receipts")
    files = include_stage1()

    def add(k, v):
        p = PurePosixPath(k)
        if p.is_absolute() or ".." in p.parts or k in files:
            raise ValueError(("Unsafe or duplicate archive entry", k))
        if p.suffix != ".xlsx":
            if p.suffix not in (".csv", ".json", ".svg", ".md"):
                raise ValueError("Only summarized material belongs here")
            contents = v.decode("utf-8-sig")
            if any(
                token in contents
                for token in (
                    "/home/",
                    "hplab",
                    "BEGIN PRIVATE KEY",
                    "github_pat_",
                    "ghp_",
                )
            ):
                raise ValueError(("Redact local paths", k))
        files[k] = v

    attempts()
    for area in (Y, M, C):
        base = SHARE / area
        for path in sorted((base / "figures").glob("*.svg")):
            add(area + "/" + path.name, path.read_bytes())
        for path in sorted((base / "data").rglob("*")):
            if path.suffix not in (".csv", ".json"):
                continue
            name = f"{area}/1227/{path.name}"
            if area == C and path.parent == BASE:
                name = f"{area}/checks/{path.name}"
            add(name, path.read_bytes())
    for name, src in details():
        add(name, src.read_bytes())
    add("study.xlsx", BOOK.read_bytes())
    add("README.md", description(summary).encode())
    files["SHA256SUMS"] = "".join(
        f"{checksum(files[name])}  {name}\n" for name in sorted(files)
    ).encode()
    return files, datetime.fromisoformat(status["updated"])


def publish():
    files, stamp = collect()
    tmp = TARGET.with_suffix(".work")
    with ZipFile(tmp, "w") as z:
        for name in sorted(files):
            entry = ZipInfo(name, stamp.timetuple()[:6])
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, files[name], compress_type=ZIP_DEFLATED, compresslevel=7)
    with ZipFile(tmp) as z:
        checked = inventory(z)
        if z.testzip() or len(checked) < 150:
            raise ValueError("Incomplete evidence")
        for name in checked:
            data = z.read(name)
            if name.endswith(".csv"):
                reader = csv.reader(io.StringIO(data.decode("utf-8-sig")))
                count = len(next(reader))
                if not count or any(len(row) != count for row in reader):
                    raise ValueError(("CSV schema mismatch", name))
        print("Archive entries", len(checked), "bytes", tmp.stat().st_size, flush=True)
    tmp.replace(TARGET)


if __name__ == "__main__":
    publish()
