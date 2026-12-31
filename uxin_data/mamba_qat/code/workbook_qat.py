"""Create a filterable workbook matching the machine-readable results and charts."""

import argparse
import sys
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from publication import ROOT, Y_SHORT, View, read

sys.path.insert(0, str(ROOT.parents[1] / ".work/quantize"))
from final06.overview_book import HEAD, NS, PKG, REL, letter, sheet, styles

HEADERS = {
    "scope": "更新區域",
    "method": "更新方式",
    "group": "組別",
    "n": "配對數",
    "AP": "Pose AP",
    "AP50": "Pose AP50",
    "AP75": "Pose AP75",
    "AP_M": "Pose AP (M)",
    "AP_L": "Pose AP (L)",
    "yolo": "YOLO C6",
    "pose": "姿態模型",
    "detector": "偵測器",
    "yolo_seed": "YOLO 種子",
    "pose_seed": "姿態種子",
    "delta": "AP 差",
    "delta_low": "95% 下限",
    "delta_high": "95% 上限",
    "bootstrap_delta_mean": "重抽平均差",
    "bootstrap_delta_median": "重抽中位差",
    "delta_AP50": "AP50 差",
    "delta_AP75": "AP75 差",
    "family_low": "校正下限",
    "family_high": "校正上限",
    "min": "最低 AP",
    "max": "最高 AP",
    "sd": "AP 標準差",
    "wins": "高於雙 PTQ",
    "pose_wins": "換姿態勝次",
    "yolo_wins": "換 YOLO 勝次",
    "pose_effect": "換姿態 AP 差",
    "pose_low": "姿態下限",
    "pose_high": "姿態上限",
    "yolo_effect": "換 YOLO AP 差",
    "yolo_low": "YOLO 下限",
    "yolo_high": "YOLO 上限",
    "interaction": "交互作用",
    "interaction_low": "交互下限",
    "interaction_high": "交互上限",
    "nonpilot_n": "確認配對數",
    "nonpilot_AP": "確認 AP",
    "nonpilot_delta": "確認 AP 差",
    "nonpilot_wins": "確認勝次",
    "pose_joint_hits": "多命中關節",
    "pose_arms_hit": "多命中手腕與手肘",
    "cell_change_pct": "選格改變 (%)",
    "xy_change_pct": "座標改變 (%)",
    "score_change_pct": "信心改變 (%)",
    "crop_shift_mean": "平均移動 (px)",
    "crop_shift_p95": "移動 P95 (px)",
    "gt_AP": "固定框 AP",
    "gt_AP50": "固定框 AP50",
    "gt_AP75": "固定框 AP75",
    "pose_qms_bytes": "姿態 QMS (B)",
    "det_qms_bytes": "YOLO QMS (B)",
    "pair_qms_bytes": "合計 QMS (B)",
    "pose_bytes": "姿態原始檔 (B)",
    "boxes": "人框數",
    "person_AP": "人框 AP",
    "person_AP50": "人框 AP50",
    "person_AP75": "人框 AP75",
    "endpoints": "BBAT 端點 (%)",
    "PCK_all": "全關節 PCK",
    "wrists": "手腕 PCK",
    "elbows": "手肘 PCK",
    "arms": "手腕與手肘 PCK",
    "delta_wrists": "手腕差",
    "delta_elbows": "手肘差",
    "AP75_matched": "OKS .75 命中",
    "AP75_recall": "AR75 (%)",
    "AP75_grid": "AP75 取樣點數",
    "AP75_at_81": "81% 點貢獻",
    "delta_AP75_at_81": "81% 點貢獻差",
    "AP50_matched": "OKS .50 命中",
    "AP50_recall": "AR50 (%)",
    "AP50_grid": "AP50 取樣點數",
    "AP50_at_90": "90% 點貢獻",
    "delta_AP50_at_90": "90% 點貢獻差",
    "envelope_AP": "連續積分 AP",
    "delta_envelope_AP": "連續積分 AP 差",
    "PTQ": "C6 PTQ",
    "Original": "C6 QAT",
    "Reduced": "C6 QAT × 1/20",
    "delta_PTQ": "PTQ 差",
    "delta_Original": "QAT 差",
    "delta_Reduced": "1/20 差",
    "subset": "含標註類別",
    "images": "影像數",
    "GT": "有效人物",
    "arms_labelled": "手腕與手肘標註",
    "arms_hit": "手腕與手肘命中",
    "delta_AP": "姿態 AP 差",
    "delta_arms": "手腕與手肘差",
    "arms_low": "PCK 差下限",
    "arms_high": "PCK 差上限",
    "weight_lr": "權重 LR",
    "step_lr": "步階 LR",
    "fit": "訓練裁切",
    "check": "檢核裁切",
    "updates": "更新步數",
    "matrices": "矩陣數",
    "code_pct": "變碼 (%)",
    "multiplier_pct": "調整乘數 (%)",
    "value_pct": "調整權值 (%)",
    "saturated_offset": "邊界偏移數",
    "initial_vector_nmse": "初始向量 NMSE",
    "final_vector_nmse": "最終向量 NMSE",
    "initial_cell_pct": "初始換格 (%)",
    "final_cell_pct": "最終換格 (%)",
    "epoch": "輪次",
    "objective": "檢核損失",
    "vector_nmse": "向量 NMSE",
    "cell_change_fraction": "換格比例",
    "seed": "種子",
    "trial": "試驗編號",
    "initial": "初始損失",
    "final": "48 步損失",
    "selected": "採用",
    "joint": "關節",
    "labelled": "標註數",
    "hits": "命中數",
    "matched": "已配對",
    "max_recall": "最大召回率 (%)",
    "recall_points": "取樣點數",
    "contribution_81": "81% 貢獻",
    "contribution_90": "90% 貢獻",
    "after_nms": "NMS 後",
}
for prefix, title in (
    ("ball", "BBAT 球"),
    ("bat", "BBAT 棒"),
    ("coco_ball", "COCO 球"),
    ("coco_bat", "COCO 棒"),
    ("mlb", "MLB 球"),
):
    for metric in ("AP", "AP50", "AP75", "P", "R", "F1", "TP", "FP", "FN"):
        HEADERS[prefix + "_" + metric] = title + " " + metric


def sections(v):
    out = {}

    def add(title, caption, rows, keys, override=None):
        cols = keys.split()
        labels = HEADERS | (override or {})
        names = [labels.get(k, k) for k in cols]
        assert rows and len(set(names)) == len(names)

        def field(r, k):
            return Y_SHORT[r[k]] if k == "yolo" else r[k]

        out[title] = (caption, names, [[field(r, k) for k in cols] for r in rows])

    baseline = "以 C6 PTQ 搭配 N5 / N6 / H5 / N7 PTQ 為基準。"
    s = "yolo scope method n AP AP50 AP75 delta "
    add(
        "串接比較",
        baseline
        + "各欄為 5,000 張 COCO 原圖的 Pose AP。前三區包含 Backbone、SS2D、Transformer。",
        v.compare(),
        "scope method PTQ Original Reduced delta_PTQ delta_Original delta_Reduced group",
    )
    add(
        "固定偵測器",
        "固定 C6 PTQ 的 11,008 個人框。每組 3 個種子。校正區間涵蓋 18 個主要比較。",
        v.pose,
        "scope method AP AP50 AP75 delta delta_low delta_high wins min max sd family_low family_high wrists elbows gt_AP pose_qms_bytes bootstrap_delta_mean bootstrap_delta_median group",
    )
    add(
        "固定姿態",
        "固定四區 PTQ。每個 YOLO 使用自己的框。COCO 運動用球涵蓋多種球類，BBAT 只評棒球場景。",
        v.yolo,
        "yolo n AP AP50 AP75 delta delta_low delta_high person_AP coco_ball_AP coco_bat_AP ball_AP bat_AP mlb_AP boxes pair_qms_bytes",
    )
    add(
        "完整平均值",
        baseline + "分別平均 1、3 或 9 個模型配對。共同使用種子的配對彼此相關。",
        v.matrix,
        s
        + "delta_low delta_high wins min max sd delta_AP50 delta_AP75 AP_M AP_L AR PCK_all wrists elbows arms delta_wrists delta_elbows person_AP ball_AP bat_AP pair_qms_bytes group",
    )
    add(
        "換模型的影響",
        "固定另一側再替換。交互作用為兩側同時替換的分差扣除在雙 PTQ 上單獨替換的兩個分差。上下限為影像配對 95% 區間。",
        v.matrix,
        "yolo scope method n AP delta pose_effect pose_low pose_high pose_wins yolo_effect yolo_low yolo_high yolo_wins interaction interaction_low interaction_high group",
    )
    add(
        "排除試跑種子",
        "任一側使用 1221 的配對都排除。1222、1223 仍用相同驗證影像。",
        v.matrix,
        "yolo scope method n AP delta wins nonpilot_n nonpilot_AP nonpilot_delta nonpilot_wins group",
    )
    add(
        "同框定位變化",
        "同一個偵測器，與姿態 PTQ 比較。位移以 192 × 256 裁切內的像素計算。多命中數以標註為準，負數表示減少。",
        v.matrix,
        "yolo scope method n AP pose_effect pose_joint_hits pose_arms_hit cell_change_pct xy_change_pct score_change_pct crop_shift_mean crop_shift_p95 group",
    )
    add(
        "逐模型配對",
        baseline + "每列可直接對應兩份模型。所有配對均以原圖評分。",
        v.raw,
        "detector pose scope method yolo yolo_seed pose_seed AP AP50 AP75 delta delta_low delta_high pose_effect yolo_effect interaction AP_M AP_L AR PCK_all wrists elbows arms person_AP ball_AP bat_AP boxes after_nms det_qms_bytes pose_qms_bytes pair_qms_bytes group",
    )
    add(
        "COCO 偵測",
        "每份 C6 只列一次。COCO val2017 的 5,000 張原圖，人框門檻 0.25，球與球棒的 AP 使用 0.001。",
        v.box,
        "detector yolo yolo_seed person_AP person_AP50 person_AP75 coco_ball_AP coco_ball_AP50 coco_ball_AP75 coco_bat_AP coco_bat_AP50 coco_bat_AP75 boxes det_qms_bytes",
    )
    add(
        "棒球偵測",
        "BBAT 共 683 張，MLB 共 408 張。球與球棒的指標由 YOLO 決定。P、R、F1 以百分比表示。",
        v.box,
        "detector yolo yolo_seed ball_AP ball_AP50 ball_AP75 ball_P ball_R ball_F1 ball_TP ball_FP ball_FN bat_AP bat_AP50 bat_AP75 bat_P bat_R bat_F1 bat_TP bat_FP bat_FN endpoints mlb_AP mlb_AP50 mlb_AP75 mlb_F1",
    )
    add(
        "含球棒與球場景",
        "COCO 影像子集，兩組重疊 32 張，納入畫面所有人。PCK 差的上下限來自 10,000 次影像配對抽樣。",
        v.sports,
        "subset yolo scope method n images GT AP AP50 AP75 delta_AP arms_labelled arms_hit arms delta_arms arms_low arms_high group",
    )
    add(
        "召回率取樣",
        "比較 AP50 在 90% 召回率、AP75 在 81% 召回率處的貢獻。連續積分 AP 只用來診斷取樣效應，正式比較採用 COCO 的 101 點。",
        v.matrix,
        "yolo scope method n AP delta AP50 delta_AP50 AP50_matched AP50_recall AP50_grid AP50_at_90 delta_AP50_at_90 AP75 delta_AP75 AP75_matched AP75_recall AP75_grid AP75_at_81 delta_AP75_at_81 envelope_AP delta_envelope_AP group",
    )
    add(
        "固定標註框",
        "586 張影像的 1,654 個標註裁切，單獨評估姿態。這批影像與正式 COCO 5,000 張分開。",
        v.models,
        "pose scope method pose_seed gt_AP gt_AP50 gt_AP75 pose_bytes pose_qms_bytes group",
    )

    def audit(tag):
        return read(v.out / "audit" / (tag + ".csv"))

    if v.qat:
        add(
            "姿態訓練",
            "訓練從同一份 PTQ 開始，學習率依 1221 的檢核損失決定。向量 NMSE 與換格比例越低，越接近 W8 教師。",
            audit("training"),
            "pose scope method pose_seed fit check weight_lr step_lr updates matrices code_pct multiplier_pct value_pct saturated_offset initial_vector_nmse final_vector_nmse initial_cell_pct final_cell_pct",
        )
        add(
            "逐輪檢核",
            "輪次 0 是 PTQ 起點，正式模型使用第 8 輪。包含 Readout 的損失另含局部監督。換格比例介於 0 與 1。",
            audit("epochs"),
            "pose scope method seed epoch updates objective vector_nmse cell_change_fraction",
        )
        add(
            "學習率試跑",
            "每種方法用種子 1221 試 3 組學習率，依 48 步後的檢核損失選出一組，採用欄以 1 表示。",
            audit("pilots"),
            "group scope method seed trial weight_lr step_lr initial final selected",
        )
    add(
        "YOLO 訓練",
        "沿用 yolo_qat 已訓練的 H5 Neck。僅列出此次串接的 6 份 QAT，另外 1 份是 PTQ。",
        [
            r
            for r in read(ROOT.parent / "yolo_qat/audit/rates.csv")
            if r["run"] in {k["detector"] for k in v.box}
        ],
        "run divisor seed lr_weight lr_scale baseline_NMSE final_NMSE changed_codes code_pct changed_multipliers multiplier_pct",
        {
            "run": "偵測器",
            "divisor": "LR 除數",
            "lr_weight": "權重 LR",
            "lr_scale": "步階 LR",
        },
    )
    add(
        "關節定位",
        "COCO 17 個關節及手腕、手肘等彙總。PCK_all 的分母包含未配對人物，PCK_matched 只看已配對人物。",
        audit("joints"),
        "detector pose joint labelled matched hits PCK_all PCK_matched",
        {"PCK_all": "PCK_all (%)", "PCK_matched": "PCK_matched (%)"},
    )
    add(
        "各 OKS 門檻",
        "每個模型配對依 10 個 OKS 門檻計分，平均後即正式 Pose AP。",
        audit("thresholds"),
        "detector pose OKS AP matched GT max_recall recall_points contribution_81 contribution_90 envelope_AP",
        {"matched": "命中數", "AP": "該門檻 AP"},
    )
    if (v.out / "arms.csv").is_file():
        add(
            "手臂定位",
            "COCO 5,000 張的 16,671 個手腕和手肘。差值以百分點表示。校正區間涵蓋所有相對雙 PTQ 的比較。固定 YOLO 差只替換姿態模型。",
            read(v.out / "arms.csv"),
            "yolo scope method n AP wrists elbows arms arms_hit delta_arms arms_low arms_high arms_family_low arms_family_high pose_arms pose_arms_low pose_arms_high arm_wins group",
            {
                "arms_family_low": "校正下限",
                "arms_family_high": "校正上限",
                "pose_arms": "固定 YOLO 差",
                "pose_arms_low": "固定 YOLO 下限",
                "pose_arms_high": "固定 YOLO 上限",
                "arm_wins": "高於雙 PTQ",
            },
        )
    if (v.out / "early/results.csv").is_file():
        add(
            "補充輪次對照",
            "僅限前三區 Joint 和 C6 PTQ。採用第 1 至 8 輪中檢核損失最低者。這三列另計，未納入正式平均。",
            read(v.out / "early/results.csv"),
            "pose seed source epoch updates check_selected check_final PTQ_AP final_AP AP AP50 AP75 delta_final delta_final_low delta_final_high delta_ptq delta_ptq_low delta_ptq_high wrists elbows arms",
            {
                "source": "正式模型",
                "check_selected": "選取輪損失",
                "check_final": "第 8 輪損失",
                "PTQ_AP": "PTQ AP",
                "final_AP": "第 8 輪 AP",
                "AP": "選取輪 AP",
                "delta_final": "相對第 8 輪差",
                "delta_final_low": "第 8 輪差下限",
                "delta_final_high": "第 8 輪差上限",
                "delta_ptq": "相對 PTQ 差",
                "delta_ptq_low": "PTQ 差下限",
                "delta_ptq_high": "PTQ 差上限",
            },
        )
    return out


def worksheet(title, caption, headers, rows):
    xml = sheet(title, headers, rows, caption).replace(
        "06    /    ", "MambaPose    /    ", 1
    )
    precise = {
        letter(i)
        for i, h in enumerate(headers, 1)
        if any(s in h for s in ("LR", "NMSE", "損失", "換格比例"))
    }
    if not precise:
        return xml
    ET.register_namespace("", NS)
    root = ET.fromstring(xml)
    for row in root.find("{*}sheetData"):
        if int(row.attrib["r"]) < 4:
            continue
        for cell in row:
            if (
                cell.attrib["r"].rstrip("0123456789") in precise
                and cell.find("{*}v") is not None
            ):
                cell.set("s", str(int(cell.attrib["s"]) // 5 * 5 + 3))
    return ET.tostring(root, encoding="unicode")


def export(view):
    sections_by_name = sections(view)
    path = view.out / "tables.xlsx"
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zipfile:

        def emit(filename, body):
            zipfile.writestr(filename, (HEAD + body).encode("utf-8"))

        sheets = "".join(
            f'<sheet name="{title}" sheetId="{i}" r:id="rId{i}"/>'
            for i, title in enumerate(sections_by_name, 1)
        )
        emit(
            "xl/workbook.xml",
            f'<workbook xmlns="{NS}" xmlns:r="{REL}"><bookViews><workbookView activeTab="0"/></bookViews><sheets>{sheets}</sheets></workbook>',
        )
        theme = (
            styles()
            .replace('formatCode="0.000000"', 'formatCode="0.0000000"')
            .replace('formatCode="0.000"', 'formatCode="0.0000"')
            .replace("+0.000;-0.000;0.000", "+0.0000;-0.0000;0.0000")
        )
        emit("xl/styles.xml", theme)
        emit(
            "_rels/.rels",
            f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        rels = {}
        for i, (name, (caption, headers, rows)) in enumerate(
            sections_by_name.items(), 1
        ):
            member = f"worksheets/sheet{i}.xml"
            emit("xl/" + member, worksheet(name, caption, headers, rows))
            rels[member] = "worksheet"
        rels["styles.xml"] = "styles"
        listings = "".join(
            f'<Relationship Id="rId{i}" Type="{REL}/{v}" Target="{p}"/>'
            for i, (p, v) in enumerate(rels.items(), 1)
        )
        emit(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PKG}">{listings}</Relationships>',
        )
        parts = dict(rels, **{"workbook.xml": "sheet.main"})
        overrides = "".join(
            f'<Override PartName="/xl/{p}" ContentType="{mime}.{t}+xml"/>'
            for p, t in parts.items()
        )
        emit(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + overrides
            + "</Types>",
        )
    verify(path, sections_by_name)
    print(
        path.name,
        len(sections_by_name),
        "sheets",
        sum(len(rs) for _, _, rs in sections_by_name.values()),
        "rows",
    )


def verify(path, sections):
    with ZipFile(path) as z:
        assert z.testzip() is None
        for member in z.namelist():
            if member.startswith("xl/worksheets/"):
                continue
            ET.fromstring(z.read(member))
        book = ET.fromstring(z.read("xl/workbook.xml"))
        assert [s.get("name") for s in book.find("{*}sheets")] == list(sections)
        for i, (_, headers, rows) in enumerate(sections.values(), 1):
            sheet = ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
            assert sheet.find("{*}autoFilter") is not None
            values = list(sheet.find("{*}sheetData"))
            assert len(values) == len(rows) + 3
            for cells, expect in zip(values[2:], [headers, *rows], strict=True):
                for c, raw in zip(cells, expect, strict=True):
                    if isinstance(raw, (int, float)):
                        assert float(c.find("{*}v").text) == raw
                    else:
                        assert "".join(c.itertext()) == raw


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview", action="store_true")
    export(View(cli.parse_args().preview))
