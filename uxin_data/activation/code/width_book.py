"""Generate the separate workbook. The shared OOXML writer checks each exported cell."""

from unittest.mock import patch

import act_plan as p
import activation_book as book
from width_data import OUT

HEADER = {
    **book.LABELS,
    "delta": "AP 差",
    "low_95": "95% 下限",
    "high_95": "95% 上限",
    "profile": "配置 ID",
    "people": "人框數",
    "bbat_ball_AP_delta": "球 AP 差",
    "bbat_bat_AP_delta": "球棒 AP 差",
    "person_AP_delta": "人框 AP 差",
    "max_loss": "四項最大降幅",
    "byte_group_MB": "逐組對齊 MB／張",
    "byte_group_saving_pct": "對齊後節省 %",
    "int8_MB": "INT8 容器 MB／張",
    "ideal_MB": "緊密打包 MB／張",
    "saving_pct": "緊密打包節省 %",
    "pose_MB": "姿態緊密打包 MB／人",
    "yolo_MB": "偵測緊密打包 MB／張",
    "ref_crops_per_frame": "每張圖固定人數",
    "measured_boxes_ideal_MB": "實際框數緊密打包 MB／張",
    "same_bits": "同位元",
    "pose_clipped": "姿態截斷數",
    "yolo_clipped": "偵測截斷數",
    "identical": "整數相同",
    "same_integers": "同簡化版整數輸出",
    "wide_sites": "32 bit 步階位置數",
    "steps": "一般步階格式",
    "wide_stream": "18 處用寬步階",
    "stream_group": "18 處每組通道數",
    "stream_clips": "18 處截斷數",
    "norm_zero_pct": "末端非零轉零 %",
    "aligned_bytes": "逐組對齊 B",
    "ideal_bytes": "緊密打包 B",
    "int8_bytes": "INT8 容器 B",
    "unit": "單位",
    "codes_per_unit": "平均碼值數",
    "code_bytes": "碼值 B",
    "step_bytes": "步階 B",
    "tolerance": "容許 AP 降幅",
    "same_only": "限同位元",
    "options": "符合條件組數",
    "groups": "抽樣單位數",
    "fixed_bits": "固定位元",
    "fixed_model": "固定模型",
    "hits": "命中數",
    "threshold": "PCK 門檻",
    "joints": "標註關節數",
    "vs_G16_delta": "較同位元 G16 差",
    "vs_G16_low_95": "較 G16 差下限",
    "vs_G16_high_95": "較 G16 差上限",
    "backbone_wide": "Backbone 寬步階",
    "ss2d_wide": "SS2D 寬步階",
    "transformer_wide": "Transformer 寬步階",
    "comparison": "比較方式",
    "ref_detector": "YOLO 基準",
    "ref_pose": "MambaPose 基準",
    "same_crops": "相同裁切",
    "packed_codes": "打包碼值數",
    "codes": "全部碼值數",
    "saved_bytes": "少寫 B",
    "reuse": "是否沿用",
    "per_unit": "每張或每人碼值數",
    "encoded_B_per_unit": "每張或每人寫入 B",
    "codes_B_per_group": "每組碼值 B",
    "step_B_per_group": "每組步階 B",
    "draws": "配對重抽次數",
    "paired_draws": "配對重抽次數",
    "seed": "隨機種子",
    "bbat_ball_AP50": "BBAT Ball AP50",
    "bbat_ball_AP75": "BBAT Ball AP75",
    "bbat_bat_AP50": "BBAT Bat AP50",
    "bbat_bat_AP75": "BBAT Bat AP75",
}

MAIN = "yolo_bits pose_bits AP AP50 AP75 delta low_95 high_95 person_AP bbat_ball_AP bbat_bat_AP person_AP_delta bbat_ball_AP_delta bbat_bat_AP_delta max_loss arms wrists byte_group_MB byte_group_saving_pct boxes pose_clipped yolo_clipped"
NOTE = "COCO val2017 5,000 張。差值相對同配置雙 A8。四項為姿態、人框、BBAT 球和球棒。寫入量含步階，固定每張 2.2042 個人框。"
DET = "scope bits person_AP person_AP50 person_AP75 bbat_ball_AP bbat_ball_AP50 bbat_ball_AP75 bbat_bat_AP bbat_bat_AP50 bbat_bat_AP75 bbat_ball_f1 bbat_bat_f1 bbat_endpoints ball_AP bat_AP mlb_ball_AP person_boxes"


def sections():
    tabs = {}

    def add(title, file, caption, fields=None, filter_rows=lambda x: True, rename=None):
        raw = [r for r in p.rows(OUT / (file + ".csv")) if filter_rows(r)]
        keys = fields.split() if fields else list(raw[0])
        labels = HEADER | (rename or {})
        names = [labels.get(k, k) for k in keys]
        assert len(set(names)) == len(names), (title, names)
        tabs[title] = (caption, names, [[book.value(r[k]) for k in keys] for r in raw])

    add(
        "簡化版同位元",
        "simple",
        "YOLO 與 MambaPose 同位元。" + NOTE,
        MAIN,
        lambda r: r["same_bits"] == "1",
    )
    add("簡化版 25 組", "simple", NOTE, MAIN)
    for prefix, title in (("simple_", "簡化版"), ("", "延伸版")):
        for field in ("AP", "AP50", "AP75"):
            add(
                title + " " + field,
                prefix + field.lower() + "_matrix",
                "直列固定 YOLO，橫向由左至右為 MambaPose A8 到 A4。兩版都將 within_norm 改為每 4 通道一組。",
            )
    add(
        "YOLO",
        "detectors",
        "uniform 同時量化輸入和層間特徵，input 只量化卷積輸入。BBAT 為驗證集，MLB 測試集僅供報告。",
        DET,
    )
    add(
        "YOLO 配對差值",
        "detector_intervals",
        "同一配置內相對 A8。COCO 與 MLB 按影像，BBAT 按來源群組配對重抽。",
    )
    add("延伸版 25 組", "selection", NOTE, MAIN)
    add("一般步階 25 組", "literal", "一般 INT16 加 28 處寬步階。" + NOTE, MAIN)
    for f, t in (("change_yolo", "只改 YOLO"), ("change_mamba", "只改 MambaPose")):
        add(
            t,
            f,
            "延伸版。固定另一端，與這一端的 A8 比較。相同 YOLO 位元使用相同的人框和裁切。",
        )
    add(
        "單獨改和一起改",
        "one_at_a_time",
        "延伸版。只改一側時，另一側固定 A8。",
        "bits yolo_AP mamba_AP both_AP yolo_AP50 mamba_AP50 both_AP50 yolo_AP75 mamba_AP75 both_AP75 yolo_delta mamba_delta both_delta",
    )
    add(
        "步階和分組",
        "hardware",
        "固定 YOLO A7。AP 差相對相同 MambaPose 位元的 w4s，延伸版對照另見原始表。",
        "profile pose_bits group steps AP AP50 AP75 delta low_95 high_95 arms wide_stream stream_group norm_zero_pct wide_sites clipped aligned_bytes scan_clips",
    )
    add(
        "A7 寬步階",
        "wide_steps",
        "固定雙 A7。差值相對 w4n。相同整數要求所有人框的座標、選格和信心分數逐筆相同。",
        "profile group AP AP50 AP75 delta low_95 high_95 same_integers backbone_wide ss2d_wide transformer_wide clipped scan_clips aligned_bytes",
    )
    add(
        "步階逐值對照",
        "simple_check",
        "延伸版減簡化版。xy_changed 計算 x 和 y 分量的改變次數。",
        rename={
            "literal": "簡化版 ID",
            "literal_AP": "簡化版 AP",
            "literal_clipped": "簡化版截斷數",
            "extended_AP": "延伸版 AP",
        },
    )
    add(
        "輸出與原分組",
        "grids",
        "4 組配置各 25 個配對。G16 只指末端 within_norm。AP 差相對同配置雙 A8。",
        "profile yolo_bits pose_bits group steps AP AP50 AP75 delta low_95 high_95 vs_G16_delta vs_G16_low_95 vs_G16_high_95 clipped extended_groups",
    )
    add(
        "配對差值",
        "paired",
        "延伸版。AP 差為當前條件減基準，95% 區間由 10,000 次配對重抽取得。",
    )
    add(
        "容許降幅",
        "simple_thresholds",
        "簡化版。四項都在指定降幅內時，列逐組對齊寫入量最小者。容許值僅供比較。",
    )
    add(
        "簡化版寫入估算",
        "simple",
        "單位 MB，以每張圖 2.2042 個人框計算。無法據此推算峰值 RAM 或實際速度。",
        "yolo_bits pose_bits AP yolo_MB pose_MB ref_crops_per_frame ideal_MB saving_pct byte_group_MB byte_group_saving_pct int8_MB measured_boxes_ideal_MB",
    )
    add(
        "簡化版 A7 位置",
        "layout_a7",
        "每個啟用位置的碼值與步階格式。reuse 為 1 時沿用碼值，寫入量不重複累計。",
    )
    add(
        "A7 打包檢查",
        "packing",
        "抽查 28 個尺寸，使用 8 個碼值打包成 7 B。小於 8 通道的組維持逐值 1 B。",
    )
    add(
        "CrowdPose",
        "crowdpose",
        "2,000 張驗證圖的標註人框。PCK 差值以 w4x8 為基準，G16 差值以相同位元的 compact 為基準。",
        rename={"delta": "PCK 差"},
    )
    add(
        "運動畫面",
        "simple_sports",
        "簡化版。COCO 運動用球或球棒畫面中的全部人物。兩組可能有重疊。",
    )
    add(
        "關節",
        "simple_joints",
        "簡化版。PCK_all 包含未配對的人物，PCK_matched 只計已配對人物。",
    )
    add("定位門檻", "simple_oks", "簡化版。Pose AP 為 10 個 OKS 門檻的平均分數。")
    return tabs


if __name__ == "__main__":
    with patch.object(book, "sections", sections), patch.object(p, "OUT", OUT):
        book.export()
