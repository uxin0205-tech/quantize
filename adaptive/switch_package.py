"""Deploy the five adjacent-code studies on the original packed integer kernels."""

import argparse
from functools import partial

from .resident_build import OUT
from .study_bundle import StudyBundle
from .switch_data import ROOT, labels
from .switch_study import verify
from .twin_package import scripts as paired_scripts

NAME = "m04-switch"


def guide(lock):
    lines = [
        "# M04　依校準分布選擇可變動的相鄰權重碼",
        "",
        "一般骨幹、SS2D、Transformer、讀出四區為 2／2／2／8 位元，矩陣輸入為 A8，狀態為 INT16。暫存、位移及累加仍含 INT32 和 INT64。配對倍率以 6 位元選一個整數對，每半組各用 2 位元選表。每個半組至多一個係數能改成相鄰碼。選表與碼值固定。",
        "",
        "r 隨機選擇可改動的位置，w 依權重誤差選擇，x 同時計入輸入通道相關性。三者在訓練中決定是否切換，推論僅需最終的 2 位元索引。small 和 large 使用 2,048 人及 8,192 人的校準池。預設 x_large 供重播，不預設哪個準確率最高。",
        "",
        "於 RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 及 NumPy 1.26.4 測試。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B verify_weights.py",
        "python -B infer.py --verify --weights weights/x_large",
        "python -B infer.py --audit --input people.npy --out joints.npz --weights weights/x_small",
        "```",
        "",
        "| 路徑 | 四區方法 | 含必要表與索引的 bytes |",
        "|---|---|---:|",
    ]
    for label, k in labels().items():
        lines.append(
            f"| `weights/{label}` | `{k}` | {lock['records'][k]['model_bytes']:,} |"
        )
    lines += [
        "",
        "## 執行",
        (OUT / "m04-3338/README.md")
        .read_text()
        .split("## 執行", 1)[1]
        .replace("weights/mixed", "weights/x_large"),
    ]
    return "\n".join(lines)


scripts = partial(paired_scripts, default="x_large", describe=guide)
bundle = StudyBundle(ROOT, NAME, labels, scripts, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "publish"))
    if p.parse_args().action == "stage":
        print(bundle.stage())
    else:
        bundle.publish()
