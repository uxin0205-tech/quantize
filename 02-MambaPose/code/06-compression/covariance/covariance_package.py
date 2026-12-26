"""Release the full 3-bit calibration experiment and its three unchanged controls."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from region_layout import read

from . import covariance_fit
from .atlas_export import pack
from .comparison_bundle import publish_bundle, verified_evidence
from .covariance import CONTROLS, ROOT, TAG
from .covariance_study import labels, nominate, records, source, verify
from .data import digest
from .export_profile import usage
from .m04_data import receipt
from .stream_decode import recover
from .stream_fit import read_model
from .stream_package import catalog, scripts, write_runtime

NAME = "m04-covariance"
BASE = ROOT / "stream"
RUNTIME = BASE / "runtime"


def guide(spec, rows):
    lines = [
        "# M04　不同校準統計下的整數模型",
        "",
        "預設為 T3。一般骨幹、SS2D、Transformer、讀出四區固定為 3／3／3／8 位元，另有全 W8 參考。",
        "矩陣輸入 A8。模型只需使用 models 內的一份 .qms 檔。離線校準用的矩陣不需要放在裝置上。",
        "",
        *usage(spec),
        "只保留一份含整數推論程式的模型，可用以下指令。",
        "",
        "```bash",
        "python -B export_profile.py --profile covc08 --out m04-covc08.zip",
        "```",
        "",
        "N3 只做組內修正。T3 亦用跨組誤差。其餘各組只改變 T3 的離線統計。",
        "covdia 僅保留對角。covall 保留完整 INT16 相關矩陣。其他代號末兩碼為等方向數的容量對照。",
        "方向依剩餘能量 v、跡減少量 c、權重殘差 e 或錯位殘差 p 選擇。",
        "h 和 w 沿用 c 的順序，依矩陣或輸出殘差誤差在三區重分配方向數。",
        "",
        "| 設定 | 整數校準檔 bytes | 原量化檔 bytes | 單檔 bytes |",
        "|---|---:|---:|---:|",
    ]
    for name, row in rows.items():
        size = (
            format(row["calibration"], ",") if row["calibration"] is not None else "—"
        )
        lines.append(f"| {name} | {size} | {row['original']:,} | {row['bytes']:,} |")
    return "\n".join(lines) + "\n"


def assemble(dest):
    if nominate() != read(ROOT / "finalists.json"):
        raise ValueError("Different nominations")
    models = {**CONTROLS, **labels()}
    data = records("dev")
    refs = covariance_fit.sources()
    spec = {
        **catalog(TAG, ["w8"]),
        "default": "t3",
        "profiles": {},
        "files": {},
        "modes": {},
    }
    files = {n: code.encode() for n, code in scripts(TAG).items()}
    out = {}
    for label, key in models.items():
        folder = source(key) / "packed" / key
        blob, best, sizes = pack(folder)
        row = data[key]
        archive = read(folder / "fixture.json")
        if archive["payload_sha256"] != row["payload_sha256"]:
            raise ValueError("Unexpected model identity")
        sig = hashlib.sha256(blob).hexdigest()
        files["models/" + label + ".qms"] = blob
        spec["files"][label] = sig
        spec["profiles"][label] = {
            "weight": label,
            "mode": "base",
            "output_sha256": archive["output_sha256"],
            "scans": archive["scan_saturations_updates"],
        }
        out[label] = {
            "key": key,
            "calibration": refs[label][1]["bytes"] if label in refs else None,
            "original": row["model_bytes"],
            "bytes": len(blob),
            "mode": best,
            "lengths": sizes,
            "sha256": sig,
        }
        print(label, best, len(blob), flush=True)
    files["fixtures.json"] = json.dumps(spec, ensure_ascii=False, indent=2).encode()
    files["README.md"] = guide(spec, out).encode()
    write_runtime(dest, files)
    receipt(BASE / "sizes.json", out)


def validate(folder):
    if nominate() != read(ROOT / "finalists.json"):
        raise ValueError("Different input study")
    models = {**CONTROLS, **labels()}
    rows = read(BASE / "sizes.json")
    sources = covariance_fit.sources()
    spec = read(folder / "fixtures.json")
    expected = {
        **catalog(TAG, ["w8"]),
        "default": "t3",
        "profiles": {},
        "files": {},
        "modes": {},
    }
    files = {n: code.encode() for n, code in scripts(TAG).items()}
    files["README.md"] = guide(spec, rows).encode()
    if set(rows) != set(models):
        raise ValueError("Models changed")
    for label, key in models.items():
        address = "models/" + label + ".qms"
        payload = (folder / address).read_bytes()
        src = source(key) / "packed" / key
        note = read(src / "fixture.json")
        old = read_model(src)
        rec = rows[label]
        if (
            recover(payload) != old
            or rec["bytes"] != len(payload)
            or rec["lengths"][rec["mode"]] != min(rec["lengths"].values())
            or rec["bytes"] != min(rec["lengths"].values())
            or rec["original"] != sum(map(len, old.values()))
            or rec["sha256"] != hashlib.sha256(payload).hexdigest()
            or rec["key"] != key
            or rec["calibration"]
            != (sources[label][1]["bytes"] if label in sources else None)
        ):
            raise ValueError(("Integer model mismatch", label))
        expected["files"][label] = rec["sha256"]
        expected["profiles"][label] = {
            "weight": label,
            "mode": "base",
            "output_sha256": note["output_sha256"],
            "scans": note["scan_saturations_updates"],
        }
        files[address] = payload
    files["fixtures.json"] = json.dumps(expected, ensure_ascii=False, indent=2).encode()
    names = {str(k.relative_to(folder)) for k in folder.rglob("*") if k.is_file()}
    if names != set(files) | {"SHA256SUMS"} or any(
        (folder / k).read_bytes() != v for k, v in files.items()
    ):
        raise ValueError("Different program or settings")
    expected_sum = "".join(f"{digest(folder / k)}  {k}\n" for k in sorted(files))
    if (folder / "SHA256SUMS").read_text() != expected_sum:
        raise ValueError("Different manifest")
    return digest(folder / "SHA256SUMS")


def verified(folder):
    return verified_evidence(folder, validate(folder), read(BASE / "verified.json"))


def publish():
    verify()
    publish_bundle(NAME, RUNTIME, verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("stage", "publish"))
    if p.parse_args().stage == "stage":
        BASE.mkdir(exist_ok=True)
        if not RUNTIME.exists():
            with TemporaryDirectory(dir=BASE) as tmp:
                stage = Path(tmp) / "runtime"
                assemble(stage)
                validate(stage)
                stage.rename(RUNTIME)
        else:
            validate(RUNTIME)
    else:
        publish()
