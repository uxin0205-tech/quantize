"""Publish integer-only models that restore the original weight bytes on demand."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from region_layout import ROOT, read

from .ans_decoder import recover
from .ans_fit import cases
from .data import digest, study
from .package import checksums, verify_bundle

OUT = ROOT / "release_adaptive"
SRC = Path(__file__).parent


def storage_source():
    code = (ROOT / "bitstorage.py").read_text()
    base = '    body = (folder / "weights.bin").read_bytes()'
    if code.count(base) != 1:
        raise ValueError("Weight interface changed")
    replacement = '    from ans_decoder import recover\n\n    body = recover((folder / "weights.ans").read_bytes(), index)'
    return code.replace(base, replacement)


def activation_source():
    code = (OUT / "m04-inputs/activation_infer.py").read_text()
    before = """    weights = root / "weights" / "mixed"
    with (weights / "weights.bin").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != records["weights_sha256"]:
            raise ValueError("Wrong activation model")"""
    after = """    weights = root / "weights" / "compact"
    # The weight loader verifies all restored bytes against this same digest.
    if json.loads((weights / "index.json").read_text())["payload_sha256"] != records["weights_sha256"]:
        raise ValueError("Wrong activation model")"""
    if code.count(before) != 1:
        raise ValueError("Activation interface changed")
    return code.replace(before, after).replace("import hashlib\n", "")


def manual(tag, records):
    rows = [
        f"# {tag.upper()} 的整數無損編碼套件",
        "",
        "部署時預設載入 balanced，指定精簡版可加上 `--weights weights/compact`。每個目錄都是獨立的一份模型，不需要其他版本或原始專案。採用 RTX 5090 和 CUDA 環境。可用 `sha256sum --check --quiet SHA256SUMS` 核對全部檔案，再用 `python -B ans_verify.py` 比較所有模型的實際 GPU 輸出和原量化版本的測試值。",
        "",
        "以整數 rANS 還原倍率和碼值，其他參數使用 DEFLATE。讀取時在 CPU 記憶體重建相同的權重位元串並核對原始 SHA-256，不另寫出解開的權重。節省的是模型儲存量，會增加載入時的 CPU 工作量。",
        "",
        "| 目錄 | 四區權重方法 | 原始量化 bytes | 無損編碼後 bytes |",
        "|---|---|---:|---:|",
    ]
    for tier, rec in records.items():
        case = rec["cases"][rec["best"]]
        rows.append(
            f"| `weights/{tier}` | `{rec['key']}` | {rec['model_bytes']:,} | {case['model_bytes']:,} |"
        )
    if tag == "m04":
        rows.extend(
            [
                "",
                "四區依序為一般骨幹、SS2D、Transformer 和讀出。t3、qa、qb 是三個 3／3／3／8 研究對照。qa、qb 用兩種大小的校準池調整既有倍率。",
                "",
                "另有 `activation_infer.py` 使用精簡權重，接受 `--profile balanced`、`--profile compact` 或 `--profile small`，輸入位元依序為 6／6／8／8、6／4／6／8 和 4／4／6／8。這裡的 profile 名稱只代表矩陣輸入。全部設定及位元組數見 `profiles.json`，可用 `python -B activation_infer.py --verify-all` 檢查。執行一般 `infer.py` 時矩陣輸入一律為 A8。",
            ]
        )
    else:
        rows.extend(
            [
                "",
                "四區依序為骨幹、特徵融合、Detect、Pose。research 是 6／6／5／6 的研究對照。",
            ]
        )
    base = (OUT / tag / "README.md").read_text()
    rows.extend(["", "## 執行", base.split("## 執行", 1)[1]])
    return "\n".join(rows)


def prepare(tag, stage, scores):
    stage.mkdir()
    for src in (OUT / tag).glob("*.py"):
        if src.name != "bitstorage.py":
            copyfile(src, stage / src.name)
    (stage / "bitstorage.py").write_text(storage_source())
    for name in ("ans_verify.py", "ans_decoder.py"):
        copyfile(SRC / name, stage / name)
    if tag == "m04":
        verify_bundle("m04-inputs", OUT)
        for name in ("profiles.json", "activation_ranges.py", "packed_activations.py"):
            copyfile(OUT / "m04-inputs" / name, stage / name)
        (stage / "activation_infer.py").write_text(activation_source())
    for tier, k in cases(tag).items():
        row = scores[tier]
        folder = stage / "weights" / tier
        folder.mkdir(parents=True)
        source = study(tag) / "packed" / k
        for src in source.iterdir():
            if src.name != "weights.bin":
                copyfile(src, folder / src.name)
        best = study(tag) / "ans" / tier / (row["best"] + ".ans")
        copyfile(best, folder / "weights.ans")
    (stage / "README.md").write_text(manual(tag, scores))


def inspect(tag, stage, scores):
    if (stage / "bitstorage.py").read_text() != storage_source():
        raise ValueError("Decoder adapter changed")
    if (
        tag == "m04"
        and (stage / "activation_infer.py").read_text() != activation_source()
    ):
        raise ValueError("Wrong input wrapper")
    for src in ("ans_verify.py", "ans_decoder.py"):
        if digest(stage / src) != digest(SRC / src):
            raise ValueError("Wrong deployed source")
    if {f.name for f in (stage / "weights").iterdir()} != set(scores):
        raise ValueError("Model inventory mismatch")
    for tier, k in cases(tag).items():
        record = scores[tier]
        folder = stage / "weights" / tier
        source = study(tag) / "packed" / k
        data = record["cases"][record["best"]]
        path = folder / "weights.ans"
        if (
            record["key"] != k
            or digest(path) != data["encoded_sha256"]
            or sum(
                f.stat().st_size for f in folder.iterdir() if f.name != "fixture.json"
            )
            != data["model_bytes"]
            or digest(source / "weights.bin") != record["frozen"]
            or any(
                digest(folder / f.name) != digest(f)
                for f in source.iterdir()
                if f.name != "weights.bin"
            )
            or recover(path.read_bytes(), read(folder / "index.json"))
            != (source / "weights.bin").read_bytes()
        ):
            raise ValueError(("Model integrity check failed", tier))


def publish(tag):
    verify_bundle(tag, OUT)
    name = tag + "-ans"
    final = OUT / name
    zipname = name + "-adaptive.zip"
    scores = {
        tier: read(study(tag) / "ans" / tier / "scores.json") for tier in cases(tag)
    }
    if not final.exists() and not (OUT / zipname).exists():
        with TemporaryDirectory(dir=OUT) as td:
            temp = Path(td)
            stage = temp / name
            prepare(tag, stage, scores)
            inspect(tag, stage, scores)
            listing = "".join(
                f"{digest(f)}  {f.relative_to(stage)}\n"
                for f in sorted(stage.rglob("*"))
                if f.is_file()
            )
            (stage / "SHA256SUMS").write_text(listing)
            with ZipFile(
                temp / zipname, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as bundle:
                for f in sorted(stage.rglob("*")):
                    if f.is_file():
                        bundle.write(f, f.relative_to(temp))
            verify_bundle(name, temp)
            stage.rename(final)
            (temp / zipname).rename(OUT / zipname)
    else:
        inspect(tag, final, scores)
    print(zipname, verify_bundle(name, OUT))
    checksums(OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=["m04", "s16"])
    publish(p.parse_args().tag)
