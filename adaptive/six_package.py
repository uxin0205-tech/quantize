"""Use the existing device reader to deploy each shortlisted 6 MB policy."""

import argparse
from functools import partial

from .resident_build import OUT
from .six_select import ROOT, labels
from .six_study import verify
from .study_bundle import StudyBundle
from .twin_package import scripts as packed_scripts

NAME = "m04-six"


def guide(lock):
    lines = [
        "# M04　在 6 MB 內依輸入和權重分布挑選四區方法",
        "",
        "四區依序為一般骨幹、SS2D、Transformer、讀出。模型以原始整數格式保存。每個資料夾都包含該模型需要的索引、查表、碼值、偏差和倍率。矩陣輸入為 A8，敏感常數與狀態使用 INT16。定點暫存與累加仍用到 INT32、INT64。測試使用 Linux、RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 和 NumPy 1.26.4。",
        "",
        "w 依權重誤差、dg 依各通道輸入能量、x 用完整二階矩、b 再考慮偏差。加入位置加權或錯位對照也選到 b。s 是使用標註及單區 AP 的對照。預設 b 為本輪提名的主要研究對象。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B verify_weights.py",
        "python -B infer.py --weights weights/b --verify",
        "python -B infer.py --weights weights/s --input people.npy --out joints.npz --audit",
        "```",
        "",
        "| 路徑 | 四區方法 | 含必要表與索引的 bytes |",
        "|---|---|---:|",
    ]
    for name, k in labels().items():
        lines.append(
            f"| `weights/{name}` | `{k}` | {lock['records'][k]['model_bytes']:,} |"
        )
    lines.extend(
        [
            "",
            "## 執行",
            (OUT / "m04-3338/README.md")
            .read_text()
            .split("## 執行", 1)[1]
            .replace("weights/mixed", "weights/b"),
        ]
    )
    return "\n".join(lines)


scripts = partial(packed_scripts, default="b", describe=guide)
bundle = StudyBundle(ROOT, NAME, labels, scripts, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "publish"))
    if p.parse_args().action == "stage":
        print(bundle.stage())
    else:
        bundle.publish()
