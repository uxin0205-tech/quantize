"""Render complete results to an isolated directory, check them, then update the public paths."""

import csv
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import assemble as a
import charts
import tables
import viewer
import workbook
from PIL import Image, ImageStat
from study import AP, CONTROL, DATA, GROUPS, NAMES, WORK, read, sha


def comparison(records):
    rows = [
        "| 權重配置 | Person AP | Ball AP | Bat AP | 檔案 MB | 縮小 | 權重相對 L2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:

        def metric(n):
            return f"{r[n + '_AP']:.3f}" + (
                f" ({r['delta_' + n + '_AP']:+.3f})" if r["key"] != "fp32" else ""
            )

        rows.append(
            f"| {r['configuration']} | "
            + " | ".join(metric(n) for n in AP)
            + f" | {r['file_MB']:.3f} | {r['file_reduction_pct']:.2f}% | {r['rel_l2_pct']:.3f}% |"
        )
    return "\n".join(rows)


PROTOCOL = """**人框用 COCO，棒球和球棒用 BBAT。** 所有模型只看原圖，關閉水平翻轉。下表採 YOLO S16 偵測框的 AP，IoU 0.50 到 0.95 每隔 0.05 計算一次再取平均，滿分 100。每張圖每類最多取 100 個框，沒有該類標註的影像也會計入誤檢。

| 指標 | 資料集 | 影像 | 標註 | 信心門檻 |
|---|---|---:|---:|---:|
| Person AP | COCO val2017 | 5,000 | 11,004 人框（含 crowd） | 0.25 |
| Ball AP | BBAT search-val | 600 | 362 顆棒球 | 0.001 |
| Bat AP | BBAT search-val | 600 | 489 支球棒 | 0.001 |

四區、Z1FP 和 QAT 的偵測比較共用以上設定。人框評量止於 YOLO，不含關節推論。棒球與球棒取偵測頭前 300 個候選，還原至原圖座標，再依類別做 IoU 0.5 的 NMS。BBAT search-val 是比較量化方法的開發集。QAT 另用 BBAT formal-val 的 683 張影像做正式驗證，兩批數據分開呈現。"""
GUIDE = """配置依序為 Backbone、Neck、Person Head、Ball & Bat Head。**FP32 是未量化原始模型，W8 已經量化。** 括號是各列減去本次 FP32 的 AP 點數，使用完整精度相減。各區 CSV 的 `vs_control_*` 另外比較相同前段設定下，本區從 W8 換成該方法的影響。"""
METHODS = """| 方法 | 權重怎麼處理 |
|---|---|
| W | 每組獨立決定尺度，再選最近的等距整數。 |
| N | 依權重分布找非等距碼值，再用全圖與物件附近的輸入統計調整每組碼值與尺度。 |
| C | 使用等距碼值和全圖輸入統計，讓不同組互相補償量化誤差。C6 對應原始實驗 ID `vp6`。 |
| LSQ | 保持原始權重不變，以輸入能量加權的重建誤差學習每組步階，共更新 24 步。 |
| H | 從 W 出發，全圖與物件附近的輸入統計各占一半。先在組內調整碼值與尺度，再補償組間誤差。Backbone 沒有這條曲線。 |
| Tri+ | 每組只有 −1、0、+1 乘上尺度三種值，校正時加入跨組補償。3b 指封裝寬度。 |
| Z1FP | 依教師模型的高信心位置離線校正 C 或 H 的球與球棒頭。校正後維持原本的位元數。 |"""


def docs(models, groups):
    fp = models["fp32"]
    baseline = [models[k] for k in a.POINTS]
    reference = models[CONTROL]
    proof = read(WORK / "fp32_check.json")
    errors = [
        "| 區域 | 卷積權重數 | FP32 MB | 量化 MB | MAE | RMSE | 相對 L2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in a.regions(read(WORK / "weights.json")):
        if r["key"] == CONTROL:
            errors.append(
                f"| {r['region']} | {r['weights']:,} | {r['fp32_conv_bytes'] / 1e6:.3f} | "
                f"{r['grid_bytes'] / 1e6:.3f} | {r['mae']:.6f} | {r['rmse']:.6f} | {r['rel_l2_pct']:.3f}% |"
            )
    errors.append(
        f"| 全部 | {reference['conv_weights']:,} | {fp['conv_bytes'] / 1e6:.3f} | "
        f"{reference['conv_bytes'] / 1e6:.3f} | {reference['mae']:.6f} | {reference['rmse']:.6f} | {reference['rel_l2_pct']:.3f}% |"
    )
    report = f"""# YOLO S16 量化前後比較

[互動圖表與分區表格](index.html) · [Excel 對照表](comparison.xlsx) · [全部圖表](figures.pdf) · [數值表](tables.pdf) · [PNG 和 SVG 合輯](../yolo_figures.zip)

**Person AP 使用 COCO val2017 的 5,000 張原圖。Ball AP 和 Bat AP 使用 BBAT search-val 的 600 張原圖。** 所有配置均為 no-flip，三項分數都是 YOLO 偵測框 AP。沿用原有目錄名稱方便查找。

## 主要配置

{GUIDE}

{comparison(baseline)}

[主要配置 CSV](summary.csv) · [全部 103 組 CSV](results.csv) · [四區權重差異 CSV](weights_by_region.csv) · [QAT 三種子平均](qat_summary.csv) · [Z1FP 配對區間](z1fp_intervals.csv) · [球與球棒獨立評分](sports_check.csv) · [評測紀錄](audit.json)

## 評分方式

{PROTOCOL}

人框沿用相同權重在 COCO val2017 的 no-flip 預測。這次用 BBAT 重新跑 FP32 與量化推論，再核對每份權重的原圖紀錄。量化模型沿用動態分組 A8、整數推論與原有查表，沒有用這次分數重新校正或選型。

**看圖方式**　同一位元數的測量點垂直對齊。實線連接 7b 到 4b，3b 星號代表原先選定的 Tri+。左側雙斜線只縮短沒有測量點的區段，請按各段的刻度讀取 AP。FP32 與 W8 放在數值表裡。兩個偵測頭彼此獨立，完全相同的曲線合併為一條。

**校正與補訓**　Z1FP 將 BBAT 的 600 張原圖依 232 個來源群組配對重抽 2,000 次，列出 95% 百分位區間。QAT 主圖與分區表保留 Backbone C6，兩種學習率各取三次訓練，表格列出平均及樣本標準差。已測完的 C5 權重仍列在 103 組完整表。

圖檔合輯的前 16 張是四區、Z1FP 與 QAT 的偵測比較。最後 4 張是 [QAT 的補充實驗](../yolo_qat/README.md)。其中正式驗證和配對區間使用 BBAT formal-val 的 683 張原圖，另外標示的 Pose AP 才包含 MambaPose。訓練曲線顯示特徵誤差 NMSE。

## 量化方法

{METHODS}

## 權重與檔案

下表將 C6 / H5 / C7 / H6 和 FP32 逐區對齊。以各區原始權重作為基準時，Neck 的相對 L2 誤差最大。判斷它對 AP 的影響時，請搭配固定前段的 [Neck 實驗](../yolo_neck/)。

{chr(10).join(errors)}

- 檔案大小以十進位 MB 計算。原始 `.pt` 是 {fp["file_bytes"]:,} B，含 19,891,680 個參數。量化檔採實際封裝的 `.qms` 大小，不含共用的程式或外部查表檔。檔案縮小同時包含壓縮、合併正規化與移除未使用分類輸出的影響。
- 對齊推論參數時先合併 130 組卷積與 BatchNorm，移除 79 個未使用的分類輸出及已由查表取代的 1,024 個訓練參數，剩 19,803,059 個參數，FP32 共 79,212,236 B。
- 數值誤差逐一比較 153 層的 19,774,528 個對應卷積權重，排除偏置、查表及 activation。MAE 是平均絕對誤差，RMSE 是均方根誤差。相對 L2 是反量化後的權重與 FP32 權重之差的 L2 範數除以 FP32 權重的 L2 範數。卷積儲存量計入分組倍率等資訊，尚未做 QMS 壓縮。
- 例如 C6 / H5 / C7 / H6 的檔案縮小 {reference["file_reduction_pct"]:.2f}%，對齊的卷積儲存量縮小 {reference["conv_reduction_pct"]:.2f}%，相對 L2 誤差為 {reference["rel_l2_pct"]:.3f}%。這三者有不同的分母。

## 核對結果

本次 102 組量化模型的兩項 BBAT AP 均與相同權重的原始評分一致。FP32 的三個 AP 已用 faster-coco-eval 和 xtcocotools 分別重算，差異小於 0.000001 AP 點。舊環境的人框 AP 為 {proof["old_person_AP"]:.6f}，本次為 {proof["person_AP"]:.6f}。兩次同一份權重的 PyTorch、cuDNN 和 OpenCV 版本不同。影像 145020 有一個人框的分數從 0.249982 變成 0.250193，因此本次多一個通過門檻的框。全 W8、C6 / H5 / C7 / H6、C5 / H5 / C7 / H6 的人框也逐筆與獨立的單張推論比對。

[重建與查核方式](code/README.md)
"""
    (a.DEST / "README.md").write_text(report, encoding="utf-8")
    section_docs(models, groups)


def section_docs(models, groups):
    fp = models["fp32"]
    for i, g in enumerate(GROUPS[:5]):
        if g not in groups:
            continue
        dest = a.REPORT / a.FILES[i]
        link = "../../yolo_coco" if i == 4 else "../yolo_coco"
        title = NAMES[i]
        source = "neck.csv" if i == 1 else "results.csv"
        numeric = "ap_table.pdf" if i == 0 else "tables.pdf"
        page = [
            f"# YOLO S16 {title} 量化實驗",
            "",
            viewer.DETAIL[i],
            "",
            f"[圖表 PDF]({charts.STEMS[i]}.pdf) · [數值表]({numeric}) · [CSV]({source}) · [完整對照表]({link}/comparison.xlsx) · [全部實驗]({link}/)",
            "",
        ]
        if i == 0:
            page.extend(
                [
                    "[在瀏覽器檢視 Backbone 圖表](index.html) · [數值表 PNG](ap_table.png) · [數值表 SVG](ap_table.svg)",
                    "",
                ]
            )
        if i == 3:
            page.extend(["[C 與 H 在 Z1FP 校正前後的 AP](z1fp/)", ""])
        page.extend(["| 圖表 | PNG | SVG |", "|---|---|---|"])
        for stem, caption in viewer.charts(i):
            page.append(
                f"| {caption} | [PNG](figures/{stem}.png) | [SVG](figures/{stem}.svg) |"
            )
        if i < 4:
            selected = [models[k] for k in [a.POINTS[i + 1], a.POINTS[i + 2]]]
            page.extend(
                [
                    "",
                    "相同位元數的點垂直對齊。縱軸雙斜線只縮短沒有測量點的區間，請按各段刻度讀取 AP。數值表另列 FP32 與 W8。",
                    "",
                    "## 本區 W8 與原先選定的設定",
                    "",
                    GUIDE,
                    "",
                    comparison([fp, *selected]),
                ]
            )
        else:
            page.extend(
                ["", f"[Z1FP 校正前後 AP 差及 95% 區間]({link}/z1fp_intervals.csv)"]
            )
        page.extend(
            [
                "",
                f"[各方法的量化方式與權重誤差]({link}/README.md#量化方法)",
                "",
                "## 本次驗證",
                "",
                PROTOCOL,
                "",
                f"完整的推論和繪圖程式在 [yolo_coco/code]({link}/code/)。本目錄原有的校正、選型和開發集紀錄保留作為權重及 BBAT 原圖數值的核對依據。重繪本版圖表請使用新程式。",
                "",
            ]
        )
        (dest / "README.md").write_text("\n".join(page), encoding="utf-8")


def check():
    import re
    from math import isclose

    manifest = read(a.DEST / "audit.json")
    truth = manifest["measurements"]
    assert len(truth) == 103
    verify_figures(20)
    assert (a.DEST / "sports_check.csv").exists()
    with ZipFile(a.DEST / "comparison.xlsx") as z:
        assert z.testzip() is None
        for k in z.namelist():
            if k.endswith((".xml", ".rels")):
                ET.fromstring(z.read(k))
        root = ET.fromstring(z.read("xl/workbook.xml"))
        assert len(root.find("{*}sheets")) == 13
        sheet = ET.fromstring(z.read("xl/worksheets/sheet10.xml"))
        mae = sheet.find('.//{*}c[@r="J5"]')
        formats = ET.fromstring(z.read("xl/styles.xml")).find("{*}cellXfs")
        assert formats[int(mae.get("s"))].get("numFmtId") == "165"
        assert 0 < float(mae.find("{*}v").text) < 0.0005
    for path in a.REPORT.rglob("*.csv"):
        with path.open(encoding="utf-8-sig") as src:
            rows = list(csv.DictReader(src))
        assert rows, path
        if "key" not in rows[0] or "flip" not in rows[0]:
            continue
        for r in rows:
            key = r["key"]
            assert r["flip"] == "False" and truth[key]["flip"] is False
            if path.name == "sports_check.csv":
                assert r["dataset"] == "BBAT search-val" and r["images"] == "600"
                name = r["metric"]
                assert name in ("ball", "bat")
                for kind in ("AP", "AP50", "AP75"):
                    assert isclose(
                        float(r[kind]),
                        truth[key]["metrics"][name + "_" + kind],
                        abs_tol=1e-6,
                        rel_tol=0,
                    )
                continue
            assert (
                r["person_images"] == "5000" and r["person_dataset"] == "COCO val2017"
            )
            assert (
                r["ball_bat_images"] == "600"
                and r["ball_bat_dataset"] == "BBAT search-val"
            )
            for n in AP:
                field = n + "_AP"
                m = truth[key]["metrics"][field]
                diff = m - truth["fp32"]["metrics"][field]
                assert float(r[field]) == m and isclose(
                    float(r["delta_" + field]), diff, abs_tol=1e-12
                )
            assert int(r["file_bytes"]) == (
                manifest["fp32"]["checkpoint_bytes"]
                if key == "fp32"
                else manifest["protocol"]["models"][key]["qms_bytes"]
            )
    for pdf in a.REPORT.rglob("*.pdf"):
        pages = len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes()))
        assert pages > 0, pdf
        if pdf.name == "figures.pdf":
            assert pages == 20
        if pdf == a.DEST / "tables.pdf":
            assert pages == 8
    print(
        "Checked archives, 20 PNG/SVG pairs, continuous paths, PDFs and all AP deltas."
    )


def verify_figures(count):
    with ZipFile(a.REPORT / "yolo_figures.zip") as z:
        assert z.testzip() is None
        files = z.namelist()
        assert len(files) == 2 * count and len(set(files)) == 2 * count
        for f in files:
            path = a.REPORT / f
            assert z.read(f) == path.read_bytes()
            if path.suffix == ".png":
                with Image.open(path) as img:
                    assert img.width > 1600 and img.height > 1200
                    assert ImageStat.Stat(img.convert("L")).stddev[0] > 8
                assert path.with_suffix(".svg").is_file()
            else:
                root = ET.parse(path)
                text = " ".join(root.getroot().itertext())
                if "person" in path.stem:
                    assert (
                        "COCO val2017" in text
                        and "5,000" in text
                        and "BBAT" not in text
                    )
                elif path.stem == "training":
                    assert "NMSE" in text
                elif "yolo_qat" in path.parts and path.stem in (
                    "intervals",
                    "validation",
                ):
                    assert (
                        "BBAT formal-val" in text
                        and "683" in text
                        and "COCO val2017" in text
                    )
                else:
                    assert "BBAT search-val" in text and "600" in text, path
                if path.stem != "training":
                    assert "no flip" in text.lower()
                assert all(
                    word not in text
                    for word in [
                        "Sports Ball",
                        "COCO Baseball Bat",
                        "Mirror",
                        "train2017",
                        "MLB",
                    ]
                )
                for series in root.iter():
                    if (
                        not series.get("id", "").startswith("series-")
                        or series.get("id") == "series-Triplus"
                    ):
                        continue
                    line = next(series.iter("{http://www.w3.org/2000/svg}path"))
                    d = line.get("d")
                    assert d.count("M") == 1 and d.count("L") == 3, (path, d)


def render():
    models, rows = a.build()
    from paired import paired

    pairs = paired()
    charts.redraw(a.REPORT, a.REPORT)
    tables.build_tables(models, rows)
    workbook.make(models, rows, pairs)
    viewer.create(models, rows)
    docs(models, rows)
    check()


def install(*, destinations=None):
    for path in a.REPORT.rglob("*"):
        if not path.is_file():
            continue
        if (
            destinations is not None
            and path.relative_to(a.REPORT).parts[0] not in destinations
        ):
            continue
        dest = DATA / path.relative_to(a.REPORT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists() and sha(path) == sha(dest):
            continue
        with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            f.write(path.read_bytes())
        p = Path(f.name)
        p.chmod(0o644)
        p.replace(dest)
        assert sha(path) == sha(dest)
    # Keep the obsolete mirror panels outside the publication tree, recoverable
    # together with all original chart sources. Only move the known old files.
    for suffix in ("png", "svg"):
        name = Path("yolo_bbathead/z1fp/figures") / ("mirror." + suffix)
        old = DATA / name
        if old.exists():
            assert sha(old) == sha(WORK / "before" / name)
            target = WORK / "retired" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            old.rename(target)


if __name__ == "__main__":
    assert __debug__
    render()
    if sys.argv[1:] == ["--install"]:
        install()
