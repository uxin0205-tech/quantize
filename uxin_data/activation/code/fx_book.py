"""Create a filterable workbook. Use the existing reader to verify every written cell."""

from unittest.mock import patch

import act_plan as p
import activation_book as book
from fx_records import OUT

LABELS = {
    "base": "全層同位元基準",
    "ssin": "SS2D 輸入",
    "ssout": "SS2D 輸出",
    "ssio": "SS2D 輸入與輸出",
    "act": "全部激活函數輸出",
    "both": "SS2D 輸入輸出與全部激活輸出",
    "matrix": "全部層間特徵",
    "otheract": "SS2D 以外的激活輸出",
    "scanact": "SS2D 內的 SiLU 輸出",
    "inner": "SS2D 其餘內部特徵",
    "ssall": "整個 SS2D",
    "pre": "激活函數輸入",
    "resid": "殘差相加結果",
    "onlyio": "只量化 SS2D 輸入與輸出",
    "onlyact": "只量化激活輸出",
    "onlyboth": "只量化兩組",
    "scanout": "掃描合併後",
    "scanio": "掃描輸入與合併後",
    "afteradd": "SS2D 殘差相加後",
    "ref": "MambaPose 維持原設定",
    "tqkv": "QKV 4 處 INT32",
    "n1i": "第一處 INT32",
    "n2i": "第二處 INT32",
    "n12i": "兩處 INT32",
    "n1g4": "第一處每 4 通道一組",
    "n2g4": "第二處每 4 通道一組",
    "n12g4": "兩處每 4 通道一組",
    "n1a8": "第一處 A8",
    "n2a8": "第二處 A8",
    "n12a8": "兩處 A8",
    "n12g8": "兩處每 8 通道一組",
    "n12g2": "兩處每 2 通道一組",
    "tpre": "MLP 激活前 3 處 INT32",
    "tnorm": "末端正規化 2 處 INT32",
    "tstream": "原有細分組 18 處 INT32",
    "tunion": "合計 27 處 INT32",
    "tg8": "9 處每 8 通道一組",
    "tg4": "9 處每 4 通道一組",
    "tg2": "9 處每 2 通道一組",
    "tqkv4": "只改 QKV 每 4 通道一組",
    "tpre4": "只改 MLP 激活前每 4 通道一組",
    "tnorm4": "只改末端正規化每 4 通道一組",
    "tsmall8": "9 處 A8",
    "tstream8": "原有細分組 18 處 A8",
    "tunion8": "合計 27 處 A8",
    "highpair": "SiLU 與 SS2D 輸出 A8",
    "highinternal": "掃描輸入及合併後 A8",
    "highmerge": "掃描合併後 A8",
    "highpost": "SS2D 殘差相加後 A8",
    "highscan": "SiLU 至掃描 A8",
    "highout": "SS2D 輸出 A8",
    "pluspair": "兩條分支多 1 bit",
}
HEADERS = {
    **book.LABELS,
    "change": "MambaPose 對照項目",
    "delta": "AP 差",
    "delta50": "AP50 差",
    "delta75": "AP75 差",
    "int32_sites": "INT32 位置數",
    "mean_shift_px": "平均位移 px",
    "median_shift_px": "位移中位數 px",
    "over_1px_pct": "位移超過 1 px 比例 %",
    "reference_score_ge_half": "基準信心 ≥ 0.5 關節數",
    "mean_shift_ge_half_px": "基準信心 ≥ 0.5 平均位移 px",
    "changed_people": "輸出改變人框數",
    "xy_changed": "座標改變關節數",
    "score_changed": "信心改變關節數",
    "selected_changed": "選格改變關節數",
    "extra_feature_bytes": "每框額外寫入 B",
    "extra_feature_pct": "額外寫入 %",
    "p95_shift_px": "P95 位移 px",
    "average_AP": "平均 AP 差",
    "first_AP": "先調整 AP 差",
    "last_AP": "最後調整 AP 差",
    "total_gap": "全區 AP 差",
    "orders": "排列數",
    "baseline_AP": "基準 AP",
    "post_silu_int32_AP": "保留 INT32 AP",
    "region": "分區",
    "pose_delta": "只改姿態 AP 差",
    "yolo_delta": "只改偵測 AP 差",
    "exact_regions": "保留 INT32 分區",
    "branch_bits": "分支位元",
    "vs_int32_delta": "相對 INT32 差",
    "single_copy_extra_bytes": "單份額外寫入 B",
    "parallel_extra_bytes": "雙分支額外寫入 B",
}

MAIN = "bits change AP AP50 AP75 delta low_95 high_95 delta50 delta75 arms elbows wrists boxes int32_sites extra_feature_bytes extra_feature_pct"
NOTE = "固定同位元的 YOLO 人框。表列位置保留 INT32，矩陣輸入維持該輪位元。AP 差與 95% 區間相對同位元基準。"


def sections():
    tabs = {}

    def add(title, filename, note, fields=None, select=lambda r: True):
        rows = [r for r in p.rows(OUT / (filename + ".csv")) if select(r)]
        names = fields.split() if fields else list(rows[0])
        heads = [HEADERS.get(k, k) for k in names]
        assert len(set(heads)) == len(heads), title
        vals = [
            [
                LABELS.get(r[k], r[k]) if k == "change" else book.value(r[k])
                for k in names
            ]
            for r in rows
        ]
        tabs[title] = (note, heads, vals)

    primary = {
        "base",
        "ssin",
        "ssout",
        "ssio",
        "act",
        "both",
        "scanact",
        "otheract",
        "matrix",
    }
    add(
        "A7 主表",
        "pose",
        NOTE,
        MAIN,
        lambda r: r["bits"] == "7" and r["change"] in primary,
    )
    add("各位元", "pose", NOTE, MAIN, lambda r: r["change"] in primary)
    add(
        "內部與殘差",
        "pose",
        NOTE,
        MAIN,
        lambda r: r["change"] in ("base", "inner", "ssall", "pre", "resid"),
    )
    add("掃描邊界", "scan", NOTE, MAIN)
    add(
        "反向量化",
        "pose",
        "全層間特徵保留 INT32 後，只加入指定位置的量化。矩陣輸入全程維持該輪位元。",
        "bits change AP AP50 AP75 arms wrists boxes int32_sites",
        lambda r: r["change"] == "matrix" or r["change"].startswith("only"),
    )
    add(
        "配對比較",
        "contrasts",
        "AP 差為 treatment 減 reference。交互作用列比較兩組和另外兩組之和。",
    )
    add(
        "整數輸出",
        "equivalence",
        "以同一批人框比較全部 17 關節的座標、選格與分數。位移使用 192 × 256 裁切影像的像素。",
    )
    add(
        "預測位移",
        "pose",
        "以相同人框及同位元基準比較。位移為裁切影像中的座標差，包含低信心關節。",
        "bits change boxes changed_people joints xy_changed selected_changed score_changed mean_shift_px median_shift_px p95_shift_px over_1px_pct reference_score_ge_half mean_shift_ge_half_px",
    )
    add(
        "分區效果",
        "region_effects",
        "A7 和 A6 各跑完 16 組組合。依 24 種恢復順序對各區的邊際 AP 差取平均。",
    )
    add(
        "分區組合", "region_combinations", NOTE, MAIN.replace("change", "exact_regions")
    )
    add(
        "YOLO 偵測",
        "detector_deltas",
        "比較 SiLU 後的非矩陣分支。COCO 與 MLB 按影像，BBAT 按來源分組，各配對重抽 2,000 次。",
    )
    add(
        "YOLO 與姿態",
        "combined",
        "本頁更換 YOLO 的 SiLU 分支並重建人框。AP 差相對原全層同位元，另列固定另一端後各自的影響。",
        "bits change detector boxes AP AP50 AP75 delta low_95 high_95 yolo_delta pose_delta",
    )
    add("各關節", "joints", "PCK_all 含未配對的人物，PCK_matched 只計已配對人物。")
    add(
        "OKS 門檻",
        "oks",
        "Pose AP 是 10 個門檻的 AP 平均。recall90_contribution 是 90% 召回率取樣點貢獻的 AP 點數。",
    )
    add(
        "運動畫面",
        "sports_frames",
        "COCO 的運動畫面子集。包含運動用球或球棒的影像中，評估所有人物。",
    )
    add(
        "量化位置",
        "sites",
        "1 表示該位置保留 INT32，0 表示使用當輪的碼值位元。反向對照的編碼相同。",
    )
    add(
        "分支位元",
        "branches",
        "分別測 SiLU、掃描合併後、輸出投影及殘差相加後。矩陣輸入不變。位元與理想寫入成本按每人框計算。",
        "bits change branch_bits AP AP50 AP75 delta low_95 high_95 vs_int32_delta single_copy_extra_bytes parallel_extra_bytes",
    )
    add(
        "Transformer 探索",
        "transformer",
        "固定同一批人框和當輪矩陣輸入。額外寫入量比較各層碼值及步階的理想總量。vs_pose8 與同框 MambaPose A8 比較。",
        "bits change sites AP AP50 AP75 delta low_95 high_95 arms wrists extra_feature_bytes extra_feature_pct pose_A8 vs_pose8_delta vs_pose8_low_95 vs_pose8_high_95",
    )
    add(
        "原版到 A7",
        "path_to_a7",
        "AP 差按表中順序逐步相減。從第二列起固定 YOLO A7 的同一批人框。",
        "order step detector pose boxes AP AP50 AP75 delta low_95 high_95 from_original",
    )
    add(
        "兩個正規化輸出",
        "normalization",
        "第一處是 within_norm_2，第二處是 within_norm。維持正規化內部運算精度，只改寫出的特徵。A7 兩處 INT32 和每 4 通道一組沿用「Transformer 探索」的結果。",
        "bits change sites AP AP50 AP75 delta low_95 high_95 arms wrists extra_feature_bytes extra_feature_pct pose_A8 vs_pose8_delta vs_pose8_low_95 vs_pose8_high_95",
    )
    add(
        "正規化捨入",
        "normalization_stats",
        "分母為量化前非零特徵。保留 INT32 的位置無須量化，非零轉零率留空。AP95 衡量嚴格定位門檻。",
    )
    return tabs


if __name__ == "__main__":
    with patch.object(book, "sections", sections), patch.object(p, "OUT", OUT):
        book.export()
