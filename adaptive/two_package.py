"""Standalone M04 2-bit research package with weight decoding inside CUDA products."""

import argparse

from .resident_build import OUT, SRC, edit, kernels
from .study_bundle import StudyBundle
from .two_data import ROOT, labels
from .two_study import verify

NAME = "m04-two-bit"


def operator():
    s = kernels((OUT / "m04-3338/integer_ops.py").read_text(), False)
    s = edit(
        s,
        "from resident_codec import attach, decode_groups, read_weight",
        "from two_device import attach, decode_groups, read_weight",
    )
    s = edit(
        s,
        "read_weight(Q, widx, mask, WB, BOOK)",
        "read_weight(Q, widx, mask, WB, BOOK, WG, N * K)",
    )
    return edit(
        s,
        "read_weight(Q, widx, idx < SIZE, WB, BOOK)",
        "read_weight(Q, widx, idx < SIZE, WB, BOOK, WG, C * R * R)",
    )


def manual(lock):
    rows = [
        "# M04 的 2 位元研究套件",
        "",
        "前三區的權重以 2 位元或 T3 儲存，讀出維持 W8，矩陣輸入用 A8。GPU 直接從打包索引讀取，權重附有每組原本的 INT8 倍率，以及 0、1 或 2 位元的碼表選擇欄。SS2D 狀態與部分查表值用 INT16，定點中間值及累加使用 INT32 或 INT64。",
        "",
        "前綴 qat 代表只校準整數倍率，後綴 3228 和 2338 分別指一般骨幹、SS2D、Transformer 與讀出的權重位元，未標後綴時為 2228。tri2 只有三種合法碼，zero2 固定含零，dense2 固定對稱。flip2 和 tails2 可選一對含零或一對對稱碼表。raw2 只依權重決定碼表，adapt2 另考慮實際輸入與同列重建誤差。",
        "",
        "預設使用 qat_adapt2，方便檢查全 2 位元的前三區。執行環境沿用 PyTorch 2.7.1+cu128、Triton 3.3.1、NumPy 1.26.4 和 RTX 5090。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B verify_weights.py",
        "python -B infer.py --verify --weights weights/qat_adapt2_3228",
        "python -B infer.py --weights weights/qat_adapt2 --input people.npy --out joints.npz --audit",
        "```",
        "",
        "| 目錄 | 四區設定 | 模型 bytes |",
        "|---|---|---:|",
    ]
    for name, k in labels().items():
        rows.append(
            f"| `weights/{name}` | `{k}` | {lock['records'][k]['model_bytes']:,} |"
        )
    rows += [
        "",
        "## 執行",
        (OUT / "m04-3338/README.md")
        .read_text()
        .split("## 執行", 1)[1]
        .replace("weights/mixed", "weights/qat_adapt2"),
    ]
    return "\n".join(rows)


def scripts(lock):
    parent = OUT / "m04-3338"
    files = {f.name: f.read_text() for f in parent.glob("*.py")}
    files["integer_ops.py"] = operator()
    files["infer.py"] = edit(files["infer.py"], 'else "mixed"', 'else "qat_adapt2"')
    for f in ("two_codec.py", "two_device.py", "resident_codec.py"):
        files[f] = (SRC / f).read_text()
    files["verify_weights.py"] = (SRC / "ans_verify.py").read_text()
    files["README.md"] = manual(lock)
    return files


bundle = StudyBundle(ROOT, NAME, labels, scripts, verify)
check, stage, publish = bundle.check, bundle.stage, bundle.publish


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "publish"))
    if p.parse_args().action == "stage":
        print(stage())
    else:
        publish()
