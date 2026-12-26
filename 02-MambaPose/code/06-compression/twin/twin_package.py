"""Publish the audited small-scale vector lookup kernel for M04."""

import argparse

from .resident_build import OUT, SRC, edit
from .scale6_package import operator
from .study_bundle import StudyBundle
from .twin_data import ROOT, labels
from .twin_study import verify

NAME = "m04-twin"


def guide(lock):
    lines = [
        "# M04　配對倍率壓縮實驗",
        "",
        "一般骨幹、SS2D 與 Transformer 權重各為 2 位元，讀出用 8 位元。矩陣輸入用 A8，敏感常數和循環狀態使用 INT16，定點運算另有 INT32 與 INT64 的暫存及累加。測試使用 RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 與 NumPy 1.26.4。",
        "",
        "same 從原分組修正係數，half 對可平分的組再切半。qs 和 qh 是各自的倍率訓練對照。i、v、m、x 為 half 壓入配對表後的不同校準法，依序使用獨立刻度、二維距離、輸入二階矩及跨組修正。qh_ 開頭的設定從 qh 開始。shared 從 x 對共用表項做 8 回合訓練，reshared 從 qh_x 開始，含先前的 qh 訓練共 16 回合。兩版使用相同的配置，權重碼和選表不變。",
        "",
        "GPU 直接讀取 2 位元權重索引。配對方法對兩個半組共用一個 6 位元的倍率對編號，另給每半 2 位元獨立選擇權重表。不能平分的奇數個輸入通道採用原組。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B verify_weights.py",
        "python -B infer.py --verify --weights weights/shared",
        "python -B infer.py --audit --input people.npy --out joints.npz --weights weights/reshared",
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
        .replace("weights/mixed", "weights/shared"),
    ]
    return "\n".join(lines)


def scripts(lock, *, default="shared", describe=guide):
    files = {f.name: f.read_text() for f in (OUT / "m04-3338").glob("*.py")}
    files["integer_ops.py"] = edit(
        operator(), "from scale6_device import", "from twin_device import"
    )
    files["infer.py"] = edit(files["infer.py"], 'else "mixed"', f'else "{default}"')
    for name in (
        "twin_device",
        "twin_codec",
        "two_device",
        "two_codec",
        "resident_codec",
    ):
        files[name + ".py"] = (SRC / (name + ".py")).read_text()
    files["verify_weights.py"] = (SRC / "ans_verify.py").read_text()
    files["README.md"] = describe(lock)
    return files


bundle = StudyBundle(ROOT, NAME, labels, scripts, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "publish"))
    if p.parse_args().action == "stage":
        print(bundle.stage())
    else:
        bundle.publish()
