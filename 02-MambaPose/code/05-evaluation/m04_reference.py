"""Publish fixed M04 3/3/3/8 comparisons without replacing the frozen selection."""

from .reference import archive

KEYS = {
    "mixed": "qb0vb_qb0vs_qb0vt_w8",
    "initial": "qa0vb_qa0vs_qa0vt_w8",
    "base": "t3_t3_t3_w8",
}


def main():
    intro = [
        "# M04 同位元倍率訓練對照",
        "",
        "一般骨幹、SS2D、Transformer 與讀出分別採 3、3、3、8 位元。三份整數模型使用相同的矩陣碼值、區域碼表和偏差，只更換前三區的群組倍率。位元串在載入時解成 INT8。這組研究模型與主套件的三個容量選項分開。",
        "",
        "預設載入 `weights/mixed`，使用 8,192 個人物的校準池。另有 `weights/initial` 使用 2,048 人校準池，以及 `weights/base` 只做分布與二階矩校準。兩個訓練版本使用同一批 490 人檢查並保留最佳回合。未把這些人或同一影像的其他人拿來更新倍率。",
        "",
        "環境與主套件相同，使用 RTX 5090、PyTorch 2.7.1+cu128 和 Triton 3.3.1。可用 `sha256sum --check --quiet SHA256SUMS` 核對檔案。核對原始版本時執行 `python -B infer.py --verify --weights weights/base`。",
        "",
    ]
    archive("m04", "m04-3338", KEYS, intro)


if __name__ == "__main__":
    main()
