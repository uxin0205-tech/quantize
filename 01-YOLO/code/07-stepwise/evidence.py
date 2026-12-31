"""Export measurement receipts without images, prediction coordinates or model files."""

import hashlib
import io
import json
import zipfile

import numpy as np
from final06.protocol import sha

from .catalog import FOLDER, Y
from .design import OUT, VIEWS
from .prior import receipts
from .validate import det_path, score_path

ZIP = f"{Y}/{FOLDER}/evidence.zip"


def encoded(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def archive(data):
    members = {"report.json": encoded(data)}

    def include(p, name=None):
        if isinstance(p, str):
            p = OUT / p
        name = name or str(p.relative_to(OUT))
        content = p.read_bytes()
        if b"/home/" in content:
            raise ValueError(("Private path", name))
        members[name] = content

    for f in (
        "design",
        "calibration",
        "diagnostics",
        "screen",
        "locked",
        "splits",
        "sizes",
        "matched/plan",
        "matched/index",
        "matched/complete",
        "formal-plan",
        "formal",
        "activation/complete",
        "sensitivity/complete",
        "outcomes",
    ):
        include(f + ".json")
    for path in (
        "decisions",
        "activation",
        "sensitivity/formal",
        "sensitivity/dev",
        "sensitivity/mirror",
        "formal",
        "baseball",
        *VIEWS,
        "matched/dev",
        "matched/mirror",
        "budget",
        "budget/dev",
        "budget/mirror",
        "budget/repeat/dev",
        "budget/repeat/mirror",
        "budget/qms",
    ):
        for p in (OUT / path).glob("*.json"):
            include(p)
    equivalence = OUT / "equivalence/verified.json"
    if equivalence.exists():
        include(equivalence)
    for approach in data["previous_qat"].values():
        for row in approach["rows"]:
            for name, p in receipts(row["tag"]).items():
                include(p, "previous_qat/" + row["tag"] + "/" + name + ".json")
    for tag, r in data["results"].items():
        include(det_path(tag), "detection/" + tag + ".json")
        parent = r["pose_source"]
        if parent:
            include(score_path(parent), "pose/" + parent + ".json")
    with np.load(OUT / "paired.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != set(data["results"]):
            raise ValueError("Missing paired draws")
        for tag in arrays.files:
            members["draws/" + tag + ".f64"] = (
                arrays[tag].astype("<f8", copy=False).tobytes()
            )
    members["README.txt"] = (
        "YOLO 四區逐步選型實驗\n"
        "report.json 匯整所有候選、分數、權重誤差、敏感度比較與正式結果。\n"
        "dev 與 mirror 是開發集原圖和翻轉圖，decisions 存每一步的排名，locked 保存選型結果。\n"
        "matched 是選型後的兩位元對照，sensitivity 是 BBAT 去重後的檢驗。\n"
        "formal-plan 列出正式對照，formal、baseball、detection 與 pose 保存評分紀錄。\n"
        "draws 下的每個檔案為 10001 個小端序 float64 統計數字。第一個是 Pose AP 點估計，後續為同一順序的影像重抽樣。\n"
        "本資料包不含模型、原始影像或每張圖的預測。儲存浮點統計量與模型的整數資料格式無關。\n"
        "在儲存庫根目錄執行 python3 -B quantize.py verify 可重新計算排名與信賴區間。\n"
    ).encode()
    members["SHA256SUMS"] = "".join(
        hashlib.sha256(raw).hexdigest() + "  " + name + "\n"
        for name, raw in sorted(members.items())
    ).encode()
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as bundle:
        for name, raw in sorted(members.items()):
            bundle.writestr(
                zipfile.ZipInfo(name),
                raw,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            )
    return blob.getvalue()


def publish(root, files):
    for name, raw in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    records = {name: sha(root / name) for name in sorted(files)}
    (root / Y / FOLDER / "manifest.json").write_bytes(encoded(records))
