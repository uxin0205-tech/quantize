"""Numeric, filterable Excel sheets with byte-for-byte CSV value checks."""

from math import isclose
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import act_plan as p
from final06.overview_book import HEAD, NS, PKG, REL, sheet, styles

LABELS = {
    "bits": "Activation (bit)",
    "scope": "配置",
    "detector": "YOLO",
    "pose": "MambaPose",
    "yolo_bits": "YOLO 位元",
    "pose_bits": "Mamba 位元",
    "delta": "相對同配置 A8 差",
    "low_95": "95% 下限",
    "high_95": "95% 上限",
    "original_delta": "相對原始 A8 差",
    "original_low_95": "原始差下限",
    "original_high_95": "原始差上限",
    "yolo_only_AP": "只改 YOLO",
    "pose_only_AP": "只改 Mamba",
    "person_AP": "COCO Person AP",
    "ball_AP": "COCO Sports Ball AP",
    "bat_AP": "COCO Bat AP",
    "bbat_ball_AP": "BBAT Ball AP",
    "bbat_bat_AP": "BBAT Bat AP",
    "mlb_ball_AP": "MLB Ball AP",
    "bbat_endpoints": "端點 (%)",
    "arms": "手腕與手肘 (%)",
    "wrists": "手腕 (%)",
    "elbows": "手肘 (%)",
    "PCK_all": "全關節 (%)",
    "images": "影像數",
    "boxes": "人框數",
    "after_nms": "NMS 後",
    "same_width_pct": "姿態同位元 (%)",
    "scan_clips": "掃描飽和次數",
    "scan_updates": "掃描更新次數",
    "metric": "指標",
    "reference": "基準",
    "reference_AP": "基準 AP",
    "low": "下限",
    "high": "上限",
    "network": "模型",
    "policy": "設定",
    "features": "特徵位置",
    "group": "分組大小",
    "max_group": "每組通道上限",
    "vs_g16_delta": "相對原步階同位元差",
    "vs_g16_low_95": "相對原步階差下限",
    "vs_g16_high_95": "相對原步階差上限",
    "same_group_A8_delta": "相對同組 A8 差",
    "same_group_A8_low_95": "相對同組 A8 下限",
    "same_group_A8_high_95": "相對同組 A8 上限",
    "primary_A8_delta": "相對主表 A8 差",
    "primary_A8_low_95": "相對主表 A8 下限",
    "primary_A8_high_95": "相對主表 A8 上限",
    "literal_AP": "一般 INT16 AP",
    "compact_AP": "延伸 INT16 AP",
    "range_AP": "INT32 AP",
    "extended_groups": "使用延伸範圍組數",
    "ordinary_groups": "一般步階總組數",
    "extended_pct": "使用延伸範圍 (%)",
    "step_units": "步階單位",
    "matched_limit": "INT32 量值上限",
    "vs_range_delta": "延伸比 INT32 差",
    "vs_range_low_95": "延伸比 INT32 差下限",
    "vs_range_high_95": "延伸比 INT32 差上限",
    "range_vs_literal_delta": "INT32 比一般差",
    "range_vs_literal_low_95": "INT32 比一般差下限",
    "range_vs_literal_high_95": "INT32 比一般差上限",
    "literal_clipped": "一般截斷數",
    "literal_bpv": "一般 bit / 值",
    "literal_limit": "一般量值上限",
    "compact_clipped": "延伸截斷數",
    "compact_bpv": "延伸 bit / 值",
    "compact_limit": "延伸量值上限",
    "range_clipped": "INT32 截斷數",
    "range_bpv": "INT32 bit / 值",
    "step_bits": "步階位元",
    "kind": "類型",
    "region": "區域",
    "site": "位置",
    "values": "編碼數",
    "sites": "編碼位置",
    "code": "碼字位元",
    "reused": "直接沿用數",
    "nonzero": "非零值",
    "to_zero": "非零轉零",
    "clipped": "截斷數",
    "clipped_pct": "截斷 (%)",
    "zero_pct": "非零轉零 (%)",
    "code_bpv": "碼字 bit / 值",
    "step_bpv": "步階 bit / 值",
    "ideal_bpv": "合計 bit / 值",
    "relative_gain_pct": "相對改善 (%)",
    "gain_pct": "改善 (%)",
    "se_pct": "標準誤 (%)",
    "selected": "採用",
    "subset": "含標註類別",
    "arms_labelled": "手腕與手肘總數",
    "arms_hit": "手腕與手肘命中",
    "interaction": "交互作用",
    "joint": "關節",
    "labelled": "標註數",
    "matched": "配對數",
    "hits": "命中數",
    "matrix_sites": "矩陣輸入位置",
    "units": "影像或人框數",
    "evaluation": "資料來源",
    "share_pct": "比例 (%)",
}


def value(s):
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def sections():
    def add(name, file, note, fields=None):
        f = p.OUT / ("results.csv" if file == "results" else f"tables/{file}.csv")
        records = p.rows(f)
        names = fields.split() if fields else list(records[0])
        headers = [LABELS.get(k, k) for k in names]
        if "reference" in names and "delta" in names:
            headers[names.index("delta")] = "相對基準差"
        assert len(headers) == len(set(headers))
        out[name] = (note, headers, [[value(r[k]) for k in names] for r in records])

    out = {}
    primary = p.read(p.OUT / "experiment.json")["primary"]
    add(
        "主表",
        "results",
        f"{primary} ｜ 同位元，固定兩份 PTQ 權重。Pose AP、AP50、AP75 使用 COCO val2017 的 5,000 張。差以 AP 點表示，兩種 A8 基準分列。",
    )
    add(
        "姿態矩陣",
        "pose_matrix",
        "列是 YOLO，欄是 MambaPose。每格都是同一批 5,000 張的 Pose AP。",
    )
    add(
        "固定另一端",
        "results",
        "單獨改動一個模型時，另一個固定在主表 A8。只改 MambaPose 時，五組共用相同的人框。",
        "bits AP yolo_only_AP pose_only_AP person_AP bbat_ball_AP bbat_bat_AP mlb_ball_AP",
    )
    add(
        "各配置同位元",
        "equal_width",
        "input 只改矩陣輸入。uniform 加入層間特徵。scaled 擴大三處步階。protected 局部保留 A8。grouped 使用局部分組。compact 用相同儲存位元延伸步階範圍。",
    )
    add(
        "偵測與球棒端點",
        "detectors",
        "每個 YOLO 設定僅計分一次。COCO 5,000 張、BBAT 683 張、MLB 408 張。偵測分數不受 MambaPose 影響。",
    )
    add(
        "COCO 偵測差",
        "detector_intervals",
        "按影像配對重抽 2,000 次。區間是每項差異的第 2.5 與 97.5 百分位。",
    )
    add(
        "棒球偵測差",
        "sports_intervals",
        "配對重抽 2,000 次。BBAT 按 258 個來源分組。MLB 按 408 張影像。",
    )
    add(
        "兩模型差異",
        "factorial",
        "每個配置列出 25 組。交互作用為同時改動的 AP 差扣除兩個單獨改動的 AP 差。區間用 10,000 次配對重抽。",
    )
    add(
        "相同人框",
        "pose_changes",
        "每一列使用相同 YOLO 的人框，僅更換 MambaPose 配置。以列中所示的基準為準。",
    )
    add(
        "全部實測",
        "all_pairs",
        "每個完整串接只列一次。所有原始差使用矩陣輸入 A8 作為基準。",
    )
    add(
        "運動畫面",
        "sports_frames",
        "COCO 含球棒或運動用球的畫面。評估畫面中的全部人物。兩個子集有重疊。",
    )
    add("各關節", "joints", "PCK_all 的分母包含未配對人物。PCK_matched 採已配對人物。")
    add(
        "主表量化位置",
        "activation_map",
        "A(b) 代表該列採用指定的 activation 位元。步階是每組一個的額外整數，獨立計算。",
    )
    add(
        "整體覆蓋",
        "coverage",
        "YOLO 使用全部 5,000 張。MambaPose 統一使用原始 A8 的 11,008 個人框。bit / 值是理想打包估算，不代表 GPU 顯存。",
    )
    add(
        "分層統計",
        "regions",
        "直接沿用前層碼字的矩陣輸入不重複計算。非零轉零百分比的分母是非零值。截斷百分比的分母是全部值。",
    )
    add(
        "下採樣步階",
        "scale_check",
        "訓練集第一批。base 使用原步階，extended 放寬三處。誤差相對原始 A8，越低越好。",
    )
    add(
        "逐處敏感度",
        "sensitivity",
        "在 1,024 個獨立裁切上，每次只升一處為 A8。依 A5 與 A4 的相對誤差改善平均排序。",
    )
    add(
        "局部 A8 確認",
        "protection_check",
        "第一批保留的 448 個裁切。採用欄為 1 表示此組用於局部 A8 對照。",
    )
    add(
        "分組篩選",
        "group_search",
        "第二批 1,024 個裁切。分組只影響局部，所有碼字仍用相同位元。成本相對 scaled。",
    )
    add(
        "分組確認",
        "group_check",
        "第二批另保留 448 個裁切。誤差以原始 A8 產生的關節位置作參考，並非 AP。",
    )
    add(
        "姿態各 OKS 門檻",
        "oks",
        "每個配對列出 10 個相似度門檻。AP 為各門檻平均。recall90_contribution 表示 90% 召回率取樣點對該門檻 AP 的貢獻。",
    )
    add(
        "一般分組成本",
        "group_costs",
        "同位元、相同人框。僅改 MambaPose 分組上限，特殊位置仍每 2 個值一組。vs_g16 比較同一位元 grouped，這張表都使用一般步階。ideal_bpv 包含步階。",
    )
    add(
        "步階上限對照",
        "range_check",
        "固定人框與分組，比較一般 INT16、INT32 和延伸 INT16 三種 MambaPose 步階。前兩組差值為主表減去一般 INT16、主表減去 INT32。",
    )
    add(
        "相連位置篩選",
        "path_search",
        "第三批 1,024 個獨立裁切。region 開頭的各區 A8 只用於分析，沒有納入例外清單的評選。",
    )
    add(
        "相連位置確認",
        "path_check",
        "第三批另外保留 384 個裁切，比較相連位置的候選與局部 A8、同位元分組。",
    )
    return out


def export():
    tabs = sections()
    path = p.OUT / "tables.xlsx"
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:

        def put(name, raw):
            archive.writestr(name, (HEAD + raw).encode("utf-8"))

        names = "".join(
            f'<sheet name="{key}" sheetId="{i}" r:id="rId{i}"/>'
            for i, key in enumerate(tabs, 1)
        )
        put(
            "xl/workbook.xml",
            f'<workbook xmlns="{NS}" xmlns:r="{REL}"><bookViews><workbookView activeTab="0"/></bookViews><sheets>{names}</sheets></workbook>',
        )
        put(
            "xl/styles.xml",
            styles()
            .replace('formatCode="0.000"', 'formatCode="0.0000"')
            .replace("+0.000;-0.000;0.000", "+0.0000;-0.0000;0.0000"),
        )
        put(
            "_rels/.rels",
            f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        links = []
        specs = {"workbook.xml": "sheet", "styles.xml": "styles"}
        for i, (name, (caption, heads, values)) in enumerate(tabs.items(), 1):
            f = f"worksheets/sheet{i}.xml"
            links.append(
                f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="{f}"/>'
            )
            specs[f] = "worksheet"
            xml = sheet(name, heads, values, caption).replace(
                "06    /    ", "Activation    /    ", 1
            )
            put("xl/" + f, xml)
        links.append(
            f'<Relationship Id="rId{len(tabs) + 1}" Type="{REL}/styles" Target="styles.xml"/>'
        )
        put(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PKG}">{"".join(links)}</Relationships>',
        )
        parts = "".join(
            f'<Override PartName="/xl/{f}" ContentType="{mime}.{kind}.main+xml"/>'
            if kind == "sheet"
            else f'<Override PartName="/xl/{f}" ContentType="{mime}.{kind}+xml"/>'
            for f, kind in specs.items()
        )
        put(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
            + parts
            + "</Types>",
        )
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            ET.fromstring(archive.read(name))
        for i, (_, headers, rows) in enumerate(tabs.values(), 1):
            root = ET.fromstring(archive.read(f"xl/worksheets/sheet{i}.xml"))
            lines = list(root.find("{*}sheetData"))
            assert len(lines) == len(rows) + 3 and len(lines[2]) == len(headers)
            for src, line in zip(rows, lines[3:], strict=True):
                for v, cell in zip(src, line, strict=True):
                    if isinstance(v, (float, int)):
                        assert isclose(
                            float(cell.findtext("{*}v")),
                            v,
                            rel_tol=1e-13,
                            abs_tol=1e-13,
                        )
                    else:
                        assert cell.findtext("{*}is/{*}t") == v
    print(
        "Verified", len(tabs), "sheets", sum(len(t[2]) for t in tabs.values()), "rows"
    )


if __name__ == "__main__":
    export()
