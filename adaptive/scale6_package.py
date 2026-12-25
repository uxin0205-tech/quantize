"""Export and replay G16/32 references and the joint byte decoder."""

import argparse

from .resident_build import OUT, SRC, edit
from .scale6_data import ROOT
from .scale6_design import labels
from .scale6_study import verify
from .study_bundle import StudyBundle
from .two_package import operator as two_operator

NAME = "m04-scale6"


def operator():
    code = edit(
        two_operator(),
        "from two_device import attach, decode_groups, read_weight",
        "from scale6_device import attach, decode_groups, read_pair",
    )
    code = edit(
        code,
        "        w = read_weight(Q, widx, mask, WB, BOOK, WG, N * K)\n        mult = tl.load(MULT + widx // WG, mask, 0).to(tl.int32)",
        "        w, mult = read_pair(Q, MULT, widx, mask, WB, BOOK, WG, N * K)",
    )
    code = edit(
        code,
        "        mult = tl.load(MULT + widx // WG).to(tl.int32)\n        w = read_weight(Q, widx, idx < SIZE, WB, BOOK, WG, C * R * R) * tl.where(mult < 0, -mult, mult * 16)",
        "        w, mult = read_pair(Q, MULT, widx, idx < SIZE, WB, BOOK, WG, C * R * R)\n        w = w * tl.where(mult < 0, -mult, mult * 16)",
    )
    compile(code, "packed_scale6", "exec")
    return code


def manual(lock):
    rows = [
        "# M04 的 2／3／3／8 與倍率合併實驗",
        "",
        "本研究使用一般骨幹 2、SS2D 3、Transformer 3、讀出 8 位元。所有矩陣輸入用 A8，部分查表和狀態用 INT16。整數加總與部分中間結果會用 INT32 或 INT64。使用 RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 及 NumPy 1.26.4 測試。",
        "",
        "dense16 是 G16 固定對稱表。adapt16、adapt32 是 G16 與 G32 的四表。qd、qa、qg 分別從這三者調整現有倍率。ql 和 qr 均在較大的校準池上調整 adapt16，qr 另加位置特徵目標。",
        "",
        "補充研究保留原分組的解，再改成 G16。scale 只更新倍率，proposal 允許換表和索引，feedback 再逐碼修正。nf 和 nl 各自用小批、大批校準資料調整 feedback。",
        "",
        "後綴 _u、_c、_s、_x 代表每組的選表和倍率合併為 1 byte。依序是等距、頻率、敏感度與加上跨組修正。GPU 直接從合併位元組讀取兩個欄位。預設用 qa_x，對照 qa 可以看倍率再量化的影響。容量以單份權重及必要的表和索引計算。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B verify_weights.py",
        "python -B infer.py --verify --weights weights/qa_x",
        "python -B infer.py --audit --input people.npy --out joints.npz --weights weights/ql_x",
        "```",
        "",
        "| 權重路徑 | 四區方法 | 模型 bytes |",
        "|---|---|---:|",
    ]
    for key, name in labels().items():
        rows.append(
            f"| `weights/{key}` | `{name}` | {lock['records'][name]['model_bytes']:,} |"
        )
    rows += [
        "",
        "## 執行",
        (OUT / "m04-3338/README.md")
        .read_text()
        .split("## 執行", 1)[1]
        .replace("weights/mixed", "weights/qa_x"),
    ]
    return "\n".join(rows)


def scripts(lock):
    files = {f.name: f.read_text() for f in (OUT / "m04-3338").glob("*.py")}
    files["integer_ops.py"] = operator()
    files["infer.py"] = edit(files["infer.py"], 'else "mixed"', 'else "qa_x"')
    for f in (
        "scale6_device.py",
        "scale6_codec.py",
        "two_codec.py",
        "two_device.py",
        "resident_codec.py",
    ):
        files[f] = (SRC / f).read_text()
    files["verify_weights.py"] = (SRC / "ans_verify.py").read_text()
    files["README.md"] = manual(lock)
    return files


bundle = StudyBundle(ROOT, NAME, labels, scripts, verify)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "publish"))
    if p.parse_args().action == "stage":
        print(bundle.stage())
    else:
        bundle.publish()
