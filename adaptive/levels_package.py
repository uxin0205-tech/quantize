"""Deploy the six conditional level studies on the original packed integer kernels."""

import argparse
from functools import partial

from .levels_data import ROOT, labels
from .levels_study import verify
from .resident_build import OUT
from .study_bundle import StudyBundle
from .twin_package import scripts as paired_scripts

NAME = "m04-levels"


def guide(lock):
    lines = [
        "# M04　依校準分布調整每表四個整數碼值",
        "",
        "一般骨幹、SS2D、Transformer、讀出四區為 2／2／2／8 位元，矩陣輸入為 A8，狀態為 INT16。暫存、位移及累加仍含 INT32 和 INT64。配對倍率以 6 位元選一個整數對，每半組各用 2 位元選表。每個權重的索引和每半組的選表均維持起點設定。",
        "",
        "c 只調整區內共用碼值，w 依權重殘差調整，x 加入輸入通道相關性，p 將 x 的校準統計在區內輪換以作對照。每區共用一個公式，實際使用的 INT8 表在離線完成。推論讀取既有表，不需要額外分支。small 和 large 使用 2,048 人及 8,192 人的校準池。預設 x_large 供重播，不預設哪個準確率最高。",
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
