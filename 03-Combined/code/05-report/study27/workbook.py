"""One offline workbook with the three study groups and direct links to every data sheet."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from final06.overview_book import NS, export

from . import guide_sheets
from .explore import table
from .share import DATA, SHARE, C, M, Y

BOOK = SHARE / C / "study.xlsx"

PICKS = [
    ("雙 W8 基準", "w8-w8"),
    ("平衡版", "balanced-w6467"),
    ("精簡版", "compact-w6467"),
    ("W8 找人", "w8-w6467"),
    ("重校正平衡版", "r27b-w6467"),
    ("重校正精簡版", "r27c-w6467"),
    ("W4 向量監督", "compact-mvector"),
    ("小容量對照", "yfour-mchoice"),
]


def numeric(value):
    if value is None or value == "":
        return None
    if value in ("False", "True"):
        return "是" if value == "True" else "否"
    try:
        return int(value)
    except (ValueError, TypeError):
        try:
            return float(value)
        except (TypeError, ValueError):
            return str(value)


def make_tab(records, fields):
    columns = fields.split()
    keys = [c.split("=")[0] for c in columns]
    labels = [c.split("=")[-1].replace("~", " ") for c in columns]
    if not records or any(k not in records[0] for k in keys):
        raise ValueError(
            (
                "Inconsistent Excel field",
                set(keys) - set(records[0]) if records else keys,
            )
        )
    return {"headers": labels, "rows": [[numeric(r[k]) for k in keys] for r in records]}


def systems(systems):
    runs = {r["id"]: r for r in systems}
    if len(runs) != len(systems):
        raise ValueError("Nonunique system IDs")
    ap = float(runs["reference"]["AP"])
    baseline = int(runs["w8-w8"]["bytes"])
    for r in systems:
        mb = int(r["bytes"]) if r["bytes"] else None
        r.update(
            AP=float(r["AP"]),
            dAP=float(r["AP"]) - ap,
            boxes=int(r["boxes"]),
            F1=float(r["F1"]),
            bytes=mb,
            MB=mb / 1e6 if mb else None,
            saving=100 * (1 - mb / baseline) if mb else None,
        )
    return {"runs": runs}


def build(base=DATA, preview=False):
    runs = table(base / "systems.csv")
    indexed = systems(runs)
    methods = table(base / "families.csv")
    for r in methods:
        r["mb"] = float(r["bytes"]) / 1e6 if r["bytes"] else None
    tabs, notes = {}, {}

    def add(name, caption, records, fields):
        if name in tabs:
            raise ValueError(name)
        tabs[name] = make_tab(records, fields)
        notes[name] = caption

    if not preview:
        y = SHARE / Y / "data"
        m = SHARE / M / "data"

        def add_updates(category, folder):
            add(
                category + " 換碼位置",
                "三次實測合計。中心、接近、達限制及向外各有自己的分母。all 表示該區整體。實際值包含群組步階的影響。",
                table(folder / "changes.csv"),
                "arm=方法 control=對照 zone=分區 cell=起始位置 n=權重位置數 share_pct=占該區~% changed_codes_pct=換碼~% changed_values_pct=改變實際值~% both_pct=都換碼~% only_method_pct=僅本組換碼~% only_control_pct=僅對照換碼~% different_final_code_pct=最終碼不同~% closer_pct=更靠近W8~% farther_pct=更遠離W8~%",
            )

        guide_sheets.orientation(add)
        guide_sheets.selection(add, Y)
        add(
            "01 YOLO",
            "固定 6/4/6/7 MambaPose。人框 AP 與串接 Pose AP 分列。球和球棒用 BBAT，球 F1 用 MLB。空格表示本組未測。",
            table(y / "fusion-results.csv"),
            "method=方法 seed=種子 det=偵測器 person_AP=人框~AP AP=Pose~AP AP75=Pose~AP75 AR=Pose~AR boxes=人框數 hit=達標人數 BBAT_ball_AP=球~AP BBAT_bat_AP=球棒~AP MLB_ball_F1=MLB~球~F1 MLB_ball_TP=MLB~命中 MLB_ball_FP=MLB~誤報 MLB_ball_FN=MLB~漏掉 MLB_ball_AP=MLB~球~AP s16_bytes=YOLO~B holdout_nmse=檢查損失",
        )
        add(
            "01 人框校正",
            "COCO train2017 的多邊形解析修正。後者減前者，共兩款模型各兩個指標，主要區間為 98.75%。",
            table(y / "calibration-differences.csv"),
            "after=修正後 before=修正前 metric=指標 difference=差值 lo9875=下限 hi9875=上限 lo95=95%下限 hi95=95%上限",
        )
        add_updates("01", y)
        guide_sheets.selection(add, M)
        guide_sheets.coordinates(add)
        add(
            "02 MambaPose",
            "相同精簡版 YOLO 人框。標註框測試用 586 張影像及 1,654 個人，與完整 5,000 張評分分開。",
            table(m / "grid-results.csv"),
            "method=方法 seed=種子 pose=姿態模型 AP=Pose~AP AP50 AP75 AR AP_M=中型~AP AP_L=大型~AP wrists=手腕~PCK gt_box_AP=標註框~AP m04_bytes=模型~B holdout_nmse=檢查損失",
        )
        add(
            "02 遮擋驗證",
            "OCHuman 2,231 張。人框取自 YOLO 或標註。可見與遮擋 PCK 只在同一批標註框上計算，單位為百分點。",
            table(m / "ochuman.csv"),
            "det=人框來源 pose=姿態模型 arm=對照 seed=種子 boxes=人框數 person_AP=人框~AP AP=Pose~AP AP50 AP75 AR visible_pck=可見~PCK occluded_pck=遮擋~PCK visible_n=可見關節 occluded_n=遮擋關節",
        )
        add(
            "02 左右配對",
            "同一人同部位，一側可見另一側被遮擋。兩側的 PCK 差各由人體尺度減向量監督。最後比較遮擋側增益減可見側增益。只對全部配對列探索區間。",
            table(m / "paired-sides.csv"),
            "part=部位 pairs=配對數 images=影像數 people=人數 visible_left=左側可見 visible_right=右側可見 visible_vector=可見向量 visible_scale=可見尺度 visible_gain=可見增益 occluded_vector=遮擋向量 occluded_scale=遮擋尺度 occluded_gain=遮擋增益 difference=兩側增益差 low95=95%下限 high95=95%上限",
        )
        add_updates("02", m)
        guide_sheets.paired(add)
        add(
            "03 容量分配",
            "各列保留精簡版 YOLO，改壓 M04。對照為全區 T4 YOLO 搭配 W6467，兩邊總容量均在 18 至 19 MB。19 個舊方法和 9 個新方法分開校正。",
            table(base / "allocation.csv"),
            "stage=階段 name=姿態配置 bits=姿態位元 trials=次數 bytes=平均總容量~B extra_bytes=多用~B AP=Pose~AP base_AP=對照~AP difference=差值 sim_low=共同下限 sim_high=共同上限 low95=單項下限 high95=單項上限 members=組合~ID",
        )
        add(
            "03 補訓前後",
            "同一 4 位元區域的量化差距。YOLO 的 T4 固定，M04 的兩種起點都做聯合訓練。八項比較共用 95% 誤差半寬。",
            table(base / "starting-points.csv"),
            "description=比較 1221 1222 1223 estimate=差值 low=共同下限 high=共同上限 radius=共同半寬 unadjusted_low=個別下限 unadjusted_high=個別上限",
        )
    add(
        "03 方法彙整",
        "各設定取全部實測種子平均。平均容量以 MB 表示。相對原版的區間為探索用配對 95% 區間，不用來宣稱優於原版。",
        methods,
        "yolo=YOLO mamba=MambaPose trials=次數 AP=平均~AP min_AP=最低~AP max_AP=最高~AP seed_sd=種子標準差 F1 mb=平均~MB saved_vs_dual_pct=省下~% reference_delta=差原版 reference_low=下限 reference_high=上限 nondominated=在容量精度前緣 members=組合~ID",
    )
    add(
        "03 串接明細",
        "同一組 5,000 張 COCO 影像。原系統及固定原框的控制組不列總容量。省下百分比以兩份 W8 的實際封裝長度為分母。",
        runs,
        "id=組合~ID type=類別 yolo=YOLO mamba=MambaPose seed=種子 s16_bits=偵測四區 m04_bits=姿態四區 AP=Pose~AP dAP=差原版 AP50 AP75 F1 AR wrists=手腕~PCK boxes=人框數 MB=容量~MB saving=省下~% s16_bytes=YOLO~B m04_bytes=姿態~B",
    )
    if not preview:
        add(
            "03 交叉實驗",
            "兩組二乘二對照。三個種子共 24 個位置，扣除共用後為 20 個獨立配對，其中 13 個新測。",
            table(base / "pairs.csv"),
            "family=系列 condition=替換方式 seed=種子 code=組合~ID new=新增評分 AP=Pose~AP AP75 F1 boxes=人框數 total_bytes=兩份模型~B",
        )
        raw = table(base / "contrasts.csv")
        fields = "family=研究 comparison=比較 metric=指標 1221 1222 1223 mean=平均差 coverage_pct=區間~% low=下限 high=上限 without_1221=排除1221 without_1222=排除1222 without_1223=排除1223"
        add(
            "主要比較",
            "後續訓練與外部測試的 12 項事前比較。不同問題採各自的校正區間。單位為 AP 點。校正補測另見 01 人框校正。",
            [r for r in raw if r["primary"] == "True"],
            fields,
        )
        add(
            "探索比較",
            "用於解釋可能原因，區間未作多重比較校正。差值按影像配對，PCK 與 AP 的意義不同。",
            [r for r in raw if r["primary"] == "False"],
            fields,
        )
        add(
            "種子敏感度",
            "左側兩欄區間只重抽影像。右側再改變三次訓練的權重，檢查結論是否依賴特定種子。僅供敏感度分析。",
            table(base / "seed-sensitivity.csv"),
            "comparison=比較 estimate=平均差 sd_across_seeds=種子標準差 positive_seeds=正差次數 negative_seeds=負差次數 min_leave_one_out=刪一最低 max_leave_one_out=刪一最高 percentile_span=範圍~% images_low=影像下限 images_high=影像上限 images_plus_seed_weights_low=敏感度下限 images_plus_seed_weights_high=敏感度上限",
        )
        add(
            "QAT 訓練",
            "同一種子有對照時，以相同資料的對照計算差值。更新步數依訓練區域定義。有重用權重的評分只計一次訓練。",
            table(base.parent / "QAT.csv"),
            "model=模型 method=方法 seed=種子 arm=方法代碼 yolo_bits=YOLO四區 mamba_bits=姿態四區 train_job=訓練任務 updates=步數 update_unit=範圍 score_id=組合~ID Pose_AP=串接~AP control_AP=對照~AP delta_AP=差對照 control_id=對照~ID",
        )
        add(
            "正式 AP 門檻",
            "姿態去重與信心排序之後的正式成績。前五個門檻平均為寬鬆，後五個平均為嚴格。整體 AP 是十個門檻的平均。",
            table(base / "oks-ap.csv"),
            "id=組合~ID AP=Pose~AP loose=寬鬆 strict=嚴格 "
            + " ".join(f"AP{k}=AP{k}" for k in range(50, 100, 5)),
        )
        band_names = {
            "loose": "寬鬆",
            "strict": "嚴格",
            "strict_minus_loose": "嚴格減寬鬆",
        }
        add(
            "AP 門檻增益",
            "三個種子減各自的訓練起點。共同區間在 YOLO 15 個和 MambaPose 27 個差值內各自校正，僅作探索性診斷。",
            [
                {**r, "category": region, "metric": band_names[r["metric"]]}
                for region in (Y, M)
                for r in table(SHARE / region / "data/oks-bands.csv")
            ],
            "category=模型 method=方法 baseline=起點 metric=分組 1221=1221 1222=1222 1223=1223 difference=平均差 low95=逐項下限 high95=逐項上限 sim_low=共同下限 sim_high=共同上限",
        )
        sensitivity = [
            {"model": region, **r}
            for region in (Y, M)
            for r in table(SHARE / region / "data" / "thresholds.csv")
        ]
        if len(sensitivity) != 840:
            raise ValueError("Incomplete OKS sensitivity")
        add(
            "逐人達標",
            "固定人框 IoU 0.50，改變姿態 OKS 門檻。共用欄位的得失僅計兩組都配到的人。這是姿態去重前的事後檢查，不能當作 AP。",
            sensitivity,
            "model=模型 treatment=方法 baseline=對照 seed=種子 oks=門檻 before=對照達標 after=方法達標 hit_new=新增達標 hit_lost=流失達標 net_new=配對淨變動 improved_on_common=共同得 worsened_on_common=共同失 net_common=共同淨變動 net_hits=總淨變動",
        )
        add(
            "查表硬體",
            "固定 3 拍查表，按 1、2、4 埠並列。面積只計核心。時序包含測試電路。結果僅適用該器件與實作。",
            table(base / "shape-rtl.csv"),
            "design=方案 ports=讀取埠 ports_per_copy=每份供幾個埠 core_cycles=延遲拍數 valid=驗證筆數 bram_equiv=BRAM lut=LUT ff=暫存器 setup_ns=Setup~ns hold_ns=Hold~ns met=時序達標",
        )
        add(
            "右移電路",
            "改變右移與翻轉的選項，按 1、2、4 埠比較。兩個沒有右移的控制組沿用查表硬體工作表的同一批結果。",
            table(base / "shift-rtl.csv"),
            "design=方案 ports=讀取埠 ports_per_copy=每份供幾個埠 bytes=容量~B core_cycles=拍數 valid=驗證筆數 bram_equiv=BRAM lut=LUT ff=暫存器 setup_ns=Setup~ns hold_ns=Hold~ns met=時序達標",
        )
        add(
            "固定記憶體",
            "同一份資料，把基準與索引用相同的 RAMB36 保存。變化量為固定後減去自動配置的用量，時序及面積欄皆為固定後結果。",
            table(base / "matched.csv"),
            "mode=方案 ports=讀取埠 bytes=容量~B control_directory=原索引類型 directory_bram36=索引塊數 bram_equiv=BRAM delta_bram_equiv=BRAM變化 lut=LUT delta_lut=LUT變化 ff=暫存器 delta_ff=暫存器變化 setup_ns=Setup~ns hold_ns=Hold~ns met=時序達標",
        )
        add(
            "管線延遲",
            "固定 1 個埠、4 ns 目標，G 代表在分組多工後加暫存器，M 代表在解碼前加暫存器。",
            table(base / "pipeline.csv"),
            "mode=方案 cut=配置 latency=拍數 group_reg=G merge_reg=M continuous=連續筆數 bram_equiv=BRAM lut=LUT ff=暫存器 setup_ns=Setup~ns hold_ns=Hold~ns met=時序達標",
        )
    add(
        "右移查表",
        "固定 16 格一組，兩列控制沿用查表檔案工作表。節省量各自和是否翻轉相同、沒有右移的對照相比。",
        table(DATA / "shift.csv"),
        "mode=方案 parent=對照 unique_delta=組數 delta_bytes=差值~B bytes=總容量~B saved_vs_parent=較對照省~B shift_0=不右移 shift_1=右移1位 shift_2=右移2位 shift_3=右移3位 positions=逐值檢核",
    )
    add(
        "查表檔案",
        "獨立研究版的 77 組檔案。總容量包括 432 B 檔頭及目錄、基準、索引、各區段內容與固定小表。指定部署版維持 145,443 B。",
        table(DATA / "shapes.csv"),
        "mode=方案 width=每組格數 blocks=組數 wide=原值組數 constants=常數組數 unique_delta=不同差值組數 unique_wide=不同原值組數 directory_bytes=目錄~B map_bytes=基準索引~B delta_bytes=差值~B wide_bytes=原值~B fixed_bytes=固定小表~B total_bytes=總容量~B saved_vs_selected_pct=較指定版省下~%",
    )
    if not preview:
        jobs = table(base / "jobs.csv")
        for i, r in enumerate(table(base / "calibration-jobs.csv"), 1):
            jobs.append(
                {
                    **r,
                    "id": "補測" + str(i),
                    "status": r["state"],
                    "phase": "calibration",
                    "task": r["action"] + " " + r["input"],
                }
            )
        if len(jobs) != 229 or Counter(j["status"] for j in jobs) != {"done": 229}:
            raise ValueError("Incomplete snapshot")
        add(
            "實驗紀錄",
            "後續研究 215 步和獨立補測 14 步。時間為最後成功嘗試，CPU 工作沒有 GPU 配置量。各來源與失敗紀錄另列於資料包。",
            jobs,
            "id=步驟 phase=類別 task=完整任務 status=狀態 attempts=嘗試次數 seconds=執行秒數 allocated_mib=已配置~MiB reserved_mib=保留~MiB started=開始 ended=結束 sha256=結果~SHA256",
        )
    return indexed, tabs, notes


def generate(path=BOOK, base=DATA, preview=False):
    data, tabs, notes = build(base, preview)
    picks = [row for row in PICKS if row[1] in data["runs"]]
    if not preview and len(picks) != len(PICKS):
        raise ValueError("Missing reference")
    render(path, data, tabs, notes, picks)


def primer(path, project):
    data, tabs, notes = guide_sheets.primer(project)
    picks = [row for row in PICKS if row[1] in data["runs"]]
    render(path, data, tabs, notes, picks)


def worksheet(payload, name):
    # The shared XML writer has a historical run number in every title.
    title = "整數量化　／　" if name == "總覽" else "回到總覽　／　"
    text = payload.decode("utf-8").replace("06    /    ", title, 1)
    if name != "總覽":
        text = text.replace(
            "</mergeCells>",
            '</mergeCells><hyperlinks><hyperlink ref="A1" location="&apos;總覽&apos;!A1" tooltip="回到總覽"/></hyperlinks>',
        )
    if name in ("分區和方法", "方法代碼") or name.endswith("初篩"):
        header, body = text.split('</row><row r="4"', 1)
        text = header + '</row><row r="4"' + body.replace('ht="21"', 'ht="46"')
    if name.startswith("01 "):
        text = text.replace("FF12665E", "FF195C95", 1)
    if name.startswith("02 "):
        text = text.replace("FF12665E", "FF79558A", 1)
    return text.encode("utf-8")


def render(path, data, tabs, notes, picks):
    with TemporaryDirectory() as d:
        file = Path(d) / "book.xlsx"
        export(
            file,
            data,
            tabs,
            picks=picks,
            intro=notes,
            caption="COCO val2017　·　Pose AP 與 F1 都用百分制　·　容量只計兩個模型的 QMS 檔案。按下列工作表名稱查看原始數據。",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(file) as src, ZipFile(path, "w") as out:
            labels = {
                f"xl/worksheets/sheet{i}.xml": title
                for i, title in enumerate(("總覽", *tabs), 1)
            }
            for name in src.namelist():
                payload = src.read(name)
                if name in labels:
                    payload = worksheet(payload, labels[name])
                if name == "xl/styles.xml":
                    payload = payload.replace(b'wrapText="0"', b'wrapText="1"')
                ET.fromstring(payload)
                i = ZipInfo(name, (2026, 12, 27, 0, 0, 0))
                out.writestr(i, payload, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Excel record damaged")
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        if len(root.findall(f".//{{{NS}}}hyperlink")) != len(tabs):
            raise ValueError("Missing links")
        for i, tab in enumerate(tabs.values(), 2):
            xml = ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
            back = xml.find(f".//{{{NS}}}hyperlink")
            if back is None or back.attrib["location"] != "'總覽'!A1":
                raise ValueError("Missing workbook navigation")
            if len(xml.findall(f".//{{{NS}}}row")) != len(tab["rows"]) + 3:
                raise ValueError("Worksheet size mismatch")
    print("Workbook", len(tabs) + 1, "sheets", path.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", type=Path)
    opt = p.parse_args()
    if opt.preview:
        generate(opt.preview / "study.xlsx", opt.preview, True)
    else:
        generate()
