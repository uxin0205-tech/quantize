"""Publish the S16 matched-width controls, separately from the selected models."""

from .reference import archive
from .selection import verify_ledgers


def main():
    lock = verify_ledgers("s16")
    controls = lock["comparisons"]["balanced"]
    keys = {
        "mixed": controls["same_as_previous_bits"],
        "previous": controls["previous"],
    }
    tag = "s16-6656"
    lines = [
        "# S16 同位元研究對照",
        "",
        "兩個整數模型的骨幹、特徵融合、Detect、Pose 依序為 6、6、5、6 位元。這組對照在正式評估前已列入清單，看到正式成績後才另行提供下載，屬於探索性結果。主套件維持雙方向決選的兩個版本。",
        "",
        "預設為本輪分布校準的 T6／N6／L5／J6，放在 `weights/mixed`。前輪的 C6／C6／C5／C6 位於 `weights/previous`。兩版均在載入時將矩陣解為 INT8 碼。全部檔案可以用 `sha256sum --check --quiet SHA256SUMS` 核對。",
        "",
        "使用與主套件相同的 RTX 5090、PyTorch 及 Triton 環境。驗證上一輪模型時執行 `python -B infer.py --verify --weights weights/previous`。",
        "",
    ]
    archive("s16", tag, keys, lines)


if __name__ == "__main__":
    main()
