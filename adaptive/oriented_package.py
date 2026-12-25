"""Build the signed codebook distributions from independently decoded models."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from region_layout import read

from . import mirror_study, oriented_check
from .comparison_bundle import publish_bundle, verified_evidence
from .data import digest
from .export_profile import usage
from .m04_data import TAG
from .mirror_stream import DEST, OUT, variants
from .mirror_stream import NAME as ORIGINAL
from .stream_package import catalog, scripts, write_runtime

RUNTIME = DEST / "runtime"
NAME = "m04-oriented"


def guide(spec, rows):
    lines = [
        "# M04　有方向的整數碼表",
        "",
        "預設 qa_x 使用 3／3／3／8 位元權重與 A8 矩陣輸入。依序為一般骨幹、SS2D、Transformer、讀出四區。載入時依倍率分布選擇等價的整數編碼。GPU 在乘法時讀取碼表與方向。",
        "",
        *usage(spec),
        "若只需一組設定，可以匯出獨立 ZIP。",
        "",
        "```bash",
        "python -B export_profile.py --profile qa_x --out m04-qa_x.zip",
        "```",
        "",
        "w3、w4 是未訓練的兩種精度，qa 和 mixed 則在 W3 校準後學習倍率。讀出均為 W8。t 使用原碼表，o 擴大搜尋，x 額外保存方向，y 從索引和決定方向。mixed 為訓練後的 y。",
        "",
        "單檔包含推論所需的權重、常數、查表與索引。GPU 矩陣只算矩陣碼值、碼表、方向及倍率，不含偏移量、狀態或推論暫存。",
        "",
        "| 設定 | 原始 bytes | 單檔 bytes | GPU 矩陣 bytes | 其中方向額外 bytes |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in variants():
        row = rows[name]
        total, archive = row["totals"]["auto"], row["archive"]
        lines.append(
            f"| {name} | {archive['original']:,} | {archive['bytes']:,} | {total['bytes']:,} | {total['extra_bytes']:,} |"
        )
    return "\n".join(lines) + "\n"


def contents():
    mirror_study.verify()
    rows = oriented_check.verify()["cases"]
    spec = {
        **catalog(TAG, ["w8"]),
        "default": "qa_x",
        "profiles": {},
        "files": {},
        "modes": {},
    }
    code = scripts(TAG)
    for prefix in ("two", "scale6", "twin"):
        for suffix in ("codec", "device"):
            del code[f"{prefix}_{suffix}.py"]
    for name, source in (
        ("combined_device", "oriented_device"),
        ("mirror_codec", "mirror_codec"),
    ):
        code[name + ".py"] = Path(__file__).with_name(source + ".py").read_text()
    files = {n: c.encode() for n, c in code.items()}
    for label in variants():
        folder = OUT / ORIGINAL / "weights" / label
        row = read(folder / "fixture.json")
        if row["payload_sha256"] != read(folder / "index.json")["payload_sha256"]:
            raise ValueError("Unexpected model")
        files["models/" + label + ".qms"] = (DEST / label / "model.qms").read_bytes()
        spec["files"][label] = rows[label]["archive"]["sha256"]
        spec["profiles"][label] = {
            "weight": label,
            "mode": "base",
            "output_sha256": row["output_sha256"],
            "scans": row["scan_saturations_updates"],
        }
    files["fixtures.json"] = json.dumps(spec, ensure_ascii=False, indent=2).encode()
    files["README.md"] = guide(spec, rows).encode()
    return files


def validate(folder):
    files = contents()
    names = {str(k.relative_to(folder)) for k in folder.rglob("*") if k.is_file()}
    if names != set(files) | {"SHA256SUMS"} or any(
        (folder / k).read_bytes() != v for k, v in files.items()
    ):
        raise ValueError("Unexpected files")
    expected = "".join(f"{digest(folder / k)}  {k}\n" for k in sorted(files))
    if (folder / "SHA256SUMS").read_text() != expected:
        raise ValueError("Manifest mismatch")
    return digest(folder / "SHA256SUMS")


def verified(folder):
    return verified_evidence(folder, validate(folder), read(DEST / "verified.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "publish"))
    if parser.parse_args().action == "stage":
        if not RUNTIME.exists():
            with TemporaryDirectory(dir=DEST) as tmp:
                folder = Path(tmp) / "runtime"
                write_runtime(folder, contents())
                validate(folder)
                folder.rename(RUNTIME)
        else:
            validate(RUNTIME)
    else:
        from .oriented_measure import checked

        checked(RUNTIME)
        publish_bundle(NAME, RUNTIME, verified)


if __name__ == "__main__":
    main()
