"""Use the same device code for projected and fixed multiplier pairs."""

import argparse
from functools import partial

from .resident_build import OUT
from .routing_data import ROOT, labels
from .routing_study import verify
from .study_bundle import StudyBundle
from .twin_package import scripts as paired_scripts

NAME = "m04-routing"


def guide(lock):
    lines = [
        "# M04　重新選擇成對的整數倍率",
        "",
        "四區權重依序為一般骨幹 W2、SS2D W2、Transformer W2、讀出 W8。矩陣輸入為 A8。敏感常數與循環狀態使用 INT16，運算中仍有 INT32 和 INT64 的定點暫存和累加。GPU 環境為 RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 與 NumPy 1.26.4。",
        "",
        "same_large 是原寬分組，half_large 把可平分的組切半，half_large_x 將後者壓回每組一對倍率。這三個對照在大校準池更新 8 回合。其餘設定都從小校準池訓練過的 qh_x 再更新 8 回合。small 和 large 分別使用 2,048 與 8,192 人的校準池。",
        "",
        "t_large 更新共用的表項。e、g、b 固定表格，在訓練時分別用倍率距離、輸入與權重碼的二階誤差、相鄰四個半組的聯合誤差更新 6 位元索引。推論直接讀取整數索引，無需再搜尋。預設 b_large 方便重播聯合方法，不代表它在每個資料集最佳。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B verify_weights.py",
        "python -B infer.py --verify --weights weights/b_large",
        "python -B infer.py --audit --input people.npy --out joints.npz --weights weights/g_small",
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
        .replace("weights/mixed", "weights/b_large"),
    ]
    return "\n".join(lines)


scripts = partial(paired_scripts, default="b_large", describe=guide)
bundle = StudyBundle(ROOT, NAME, labels, scripts, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "publish"))
    if p.parse_args().action == "stage":
        print(bundle.stage())
    else:
        bundle.publish()
