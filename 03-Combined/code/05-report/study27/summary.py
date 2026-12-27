"""Build the three Markdown entry points from verified tables. No Git or network I/O."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from .control import OUT
from .figures import M_NAMES
from .overview import C, M, Study, decimal, signed

DOCUMENTS = OUT / "reading"
LINKS = (
    "[**四區圖解與研究結果 PDF**](03-Combined/summary.pdf) · [離線互動報告](index.html)"
    " · [Excel 實驗表](03-Combined/study.xlsx) · [75 次 QAT](03-Combined/data/QAT.csv)"
    " · [完整研究資料包](03-Combined/data/study.zip)"
)


def table(headers, rows):
    def fmt(line):
        if len(line) != len(headers):
            raise ValueError("Wrong Markdown table width")
        return (
            "| "
            + " | ".join(str(v).replace("|", "&#124;").replace("\n", " ") for v in line)
            + " |"
        )

    return "\n".join(
        [
            fmt(headers),
            fmt(["---"] + ["---:"] * (len(headers) - 1)),
            *(fmt(r) for r in rows),
        ]
    )


def replace(text, name, body):
    left, right = (f"<!-- {prefix}study27 {name} -->" for prefix in ("", "end "))
    if (
        text.count(left) != 1
        or text.count(right) != 1
        or text.index(left) >= text.index(right)
    ):
        raise ValueError(("Missing or repeated section", name))
    return (
        text.split(left, 1)[0]
        + left
        + "\n"
        + body.strip()
        + "\n"
        + right
        + text.split(right, 1)[1]
    )


def main_text(d):
    return "\n\n".join(
        (
            "### 實驗結果總覽",
            (
                "已完成 [215 個步驟](03-Combined/data/1227/jobs.csv) 與另外 14 步校正補測。"
                "共 181 筆 COCO 姿態評分，含 178 筆整數串接、2 筆固定原版人框及原版對照。"
                "另有 22 筆 OCHuman 外部評分。兩套資料分開比較。"
            ),
            "![完整 COCO 串接的容量與精度](03-Combined/figures/frontier.svg)",
            d.ranking(),
            "**YOLO**　"
            + d.yolo_message()
            + " 人物加權的單次 71.244 需要和三次結果及 MLB 球 F1 一起看。",
            "**MambaPose**　" + d.mamba_message(),
            "**外部驗證**　" + d.external_message(),
            "**兩者串接**　" + d.combined_message(),
            d.summary_line()
            + " [所有預定比較及逐種子差值](03-Combined/data/1227/contrasts.csv) · [獨立整理的創新與限制](03-Combined/innovation/)",
            "表中已整合原有與後續實驗，相同起點僅計一次。",
        )
    )


def training_text(fits):
    """Count a run once even though each fit has one record for each region."""
    rows = []
    for arm, title in M_NAMES.items():
        subset = [r for r in fits if r["arm"] == arm]
        values = []
        for seed in ("1221", "1222", "1223"):
            parts = [x for x in subset if str(x["seed"]) == seed]
            if (
                len(parts) != 3
                or {x["zone"] for x in parts} != {"backbone", "ss2d", "transformer"}
                or any(
                    len({x[k] for x in parts}) != 1
                    for k in (
                        "qms",
                        "bytes",
                        "initial_nmse",
                        "final_nmse",
                        "confirmation_AP",
                    )
                )
            ):
                raise ValueError(("Missing or different training region", arm, seed))
            values.append(parts[0])
        before, after, gt, size = (
            mean(float(r[k]) for r in values)
            for k in ("initial_nmse", "final_nmse", "confirmation_AP", "bytes")
        )
        rows.append(
            [title, f"{before:.5f}", f"{after:.5f}", decimal(gt), decimal(size / 1e6)]
        )
    return "\n\n".join(
        (
            "<details>\n<summary>訓練檢核與標註框 AP，分開看每個方法學到了什麼</summary>",
            (
                "每列是三次訓練的平均。向量誤差為檢核資料上兩組輸出相對於 W8 教師的正規化均方誤差之和，越低越好。"
                "標註框 AP 用另外 586 張影像的 1,654 個人工標註框，沒有經過 YOLO，無法直接與原系統 70.941 比高低。"
                "容量只計 MambaPose 的封裝。"
            ),
            (
                "固定碼值時，三區換碼率都為零，倍率仍會更新。對照的平均格寬組會同時調整權重和倍率。"
                "等距起點的只學步階組允許取整結果隨步階改變，和鎖住整數碼的限制不同。"
            ),
            table(["方法", "初始向量誤差", "第 8 輪誤差", "標註框 AP", "姿態 MB"], rows),
            "[各次訓練與分區統計](data/grid-fit.csv) · [各區權重更新](figures/updates.svg) · [換碼與初始位置](figures/transitions.svg)",
            "</details>",
        )
    )


def pose_text(d):
    trials = d.rows(M, "grid-results")
    rows = []
    for arm, title in M_NAMES.items():
        r = sorted((x for x in trials if x["arm"] == arm), key=lambda x: x["seed"])
        if [str(x["seed"]) for x in r] != ["1221", "1222", "1223"]:
            raise ValueError(("Unexpected seeds", arm))
        ap = [float(x["AP"]) for x in r]
        start = d.by_method(M, "lsq4" if arm.startswith("u") else "mstart")
        rows.append(
            [
                title,
                *map(decimal, ap),
                decimal(mean(ap)),
                decimal(stdev(ap)),
                signed(mean(ap) - start),
            ]
        )
    contrasts = [r[1:] for r in d.primary_table() if r[0] == "MambaPose"]
    if len(contrasts) != 5:
        raise ValueError("Missing five M04 primary results")
    return "\n\n".join(
        (
            (
                "已從整數封裝核對前三區的 53 個矩陣、12,994,160 個權重。四區採 **4/4/4/8**。"
                "每個方法各訓練 3 次、每次更新 392 步，使用第 8 輪封裝。"
                "固定原精簡版 YOLO 的 10,750 個人框，以 COCO val2017 5,000 張的串接 Pose AP 評分。"
            ),
            (
                f"前三列從等距 LSQ4 出發，起點為 {d.by_method(M, 'lsq4'):.3f}。"
                f"後六列從骨幹 T4、SS2D M4、Transformer F4 出發，起點為 {d.by_method(M, 'mstart'):.3f}。"
                "末欄對各自的起點相減。標準差只描述三次訓練的波動。"
            ),
            table(
                ["方法", "1221", "1222", "1223", "平均 AP", "標準差", "相對起點"], rows
            ),
            d.mamba_message(),
            table(["主要比較", "AP 差", "信賴水準", "配對區間", "判讀"], contrasts),
            (
                "使用相同的影像配對重抽 10,000 次。比較相同起點與相同預算的兩組，才能把額外訓練的效果分開。"
                "對每個模組額外計算的主效應與交互作用列為探索。"
            ),
            "![SS2D 和 Transformer 分別使用局部格寬的效果](figures/factorial.svg)",
            "[格寬與模型設計](code/08-grid-qat/) · [三次訓練分數](data/grid-results.csv) · [定位門檻](figures/oks-bands.svg)",
            training_text(d.rows(M, "grid-fit")),
            "下圖保留早期量化與座標監督結果。3 位元座標實驗和上表的 4 位元權重實驗分開判讀。",
        )
    )


def joint_text(d):
    gaps = {v["contrast"]: v for v in d.rows(C, "starting-points")}
    before, after, change = (gaps[k] for k in ("M0", "M1", "CHANGE"))
    methods = list(d.examples())
    pairs = d.rows(C, "pairs")
    changes = []
    for fam, title in (("lsq4", "等距起點"), ("deployment", "部署取捨")):
        values = []
        for mode in ("baseline", "yolo", "mamba", "both"):
            subset = [
                float(r["AP"])
                for r in pairs
                if r["family"] == fam and r["condition"] == mode
            ]
            if len(subset) != 3:
                raise ValueError((fam, mode))
            values.append(mean(subset))
        x = d.contrasts["combined." + fam, "interaction"]
        interaction = values[3] - values[2] - values[1] + values[0]
        if abs(interaction - float(x["mean"])) > 1e-8:
            raise ValueError(("Interaction not reproducible", fam))
        changes.append(
            [
                title,
                *map(decimal, values),
                signed(values[3] - values[0]),
                signed(interaction),
            ]
        )
    return "\n\n".join(
        (
            "### 完整比較",
            (
                "同一種做法跑 3 次時，表內使用 3 份 AP 的平均。容量以兩個實際封裝的十進位 MB 表示。"
                "原始系統單獨列為參考。最高觀察值不作為更換預設模型的唯一理由。"
            ),
            table(
                [
                    "比較",
                    "YOLO 位元",
                    "M04 位元",
                    "次數",
                    "AP",
                    "差原版",
                    "MB",
                    "省於雙 W8",
                ],
                methods,
            ),
            "[181 筆 COCO 評分](data/1227/systems.csv) · [依設定彙整](data/1227/families.csv) · [75 次 QAT](data/QAT.csv) · [逐圖重播紀錄](data/1227/replay.csv)",
            "### 原本的 LSQ4 補訓後，和分布碼表還差多少？",
            (
                f"YOLO 融合區的 T4 原本比短程 LSQ4 高 {decimal(gaps['Y0']['estimate'])} AP。"
                f"等距方法聯合訓練後，與原 T4 相差 {signed(gaps['Y1']['estimate'])} AP。T4 沒有在這組做相同預算的補訓。"
            ),
            (
                f"MambaPose 兩種起點都補訓 392 步。分布減等距的差由 {signed(before['estimate'])} 變成 {signed(after['estimate'])}，"
                f"變化 {signed(change['estimate'])} AP，共同 95% 區間 [{signed(change['low'])}, {signed(change['high'])}]。"
                "這項探索比較固定分區及更新次數，權重起點和碼表也會影響結果。"
            ),
            "![八項補訓差值與共同區間](figures/starting-points.svg)",
            "[比較設計](code/02-comparisons/STARTS.md) · [逐種子與完整區間](data/1227/starting-points.csv)",
            "### 兩個模型都換，成績會相加嗎？",
            (
                "固定相同種子，先只換 YOLO，再只換 MambaPose，最後同時替換。"
                "等距起點固定 4 位元區域，兩邊分別改用權重與步階聯合訓練。部署取捨則把精簡版與 W6467 換成 YOLO 融合區聯合訓練與 M04 兩區局部格寬，包含位元改變。"
            ),
            table(
                [
                    "實驗",
                    "起點",
                    "只換 YOLO",
                    "只換 M04",
                    "兩者都換",
                    "共同增益",
                    "交互作用",
                ],
                changes,
            ),
            d.combined_message(),
            (
                "交互作用為共同增益減掉各自單獨的增益，使用未四捨五入的分數。"
                "兩組共有 24 格、20 份不同的串接評分，其中 7 份沿用已驗證結果，13 份重跑全部影像。"
                "主要比較是兩個共同增益，單獨替換與交互作用作為診斷。"
            ),
            "![兩項串接實驗的配對區間](figures/interaction.svg)",
            "[完整交叉結果](data/1227/pairs.csv) · [所有配對區間](data/1227/contrasts.csv) · [訓練及測試流程](code/04-queue/study27/)",
        )
    )


def render(source, d):
    if d.preview:
        raise ValueError("A preview cannot be published")
    for path, make in (
        ("README.md", main_text),
        (M + "/README.md", pose_text),
        (C + "/README.md", joint_text),
    ):
        raw = (source / path).read_text(encoding="utf-8")
        if path == "README.md":
            raw = replace(raw, "files", LINKS)
        ready = replace(raw, "results", make(d))
        output = DOCUMENTS / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(ready, encoding="utf-8")
        print(path, len(ready))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path.cwd().parents[1])
    render(p.parse_args().source, Study())
