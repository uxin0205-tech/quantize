"""Bundle the controlled weight orientation experiment separately from primary M04."""

from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from region_layout import ROOT as PROJECT

from .data import digest
from .m04_data import TAG, receipt
from .mirror_data import ROOT, decoding, key, tuned
from .mirror_study import verify
from .package import checksums, verify_bundle
from .precision import scenarios, single_pass

NAME = "m04-mirror"
OUT = PROJECT / "release_adaptive"
SOURCE = Path(__file__).resolve().parent


def variants():
    result = {f"w{b}_{m}": key(m, b) for b in (3, 4) for m in "toxy"}
    result.update({("mixed" if m == "y" else "qa_" + m): tuned(m) for m in "toxy"})
    return result


def instructions(records):
    rows = [
        "# M04 權重碼表的方向實驗",
        "",
        "這是同位元的研究對照。設定名稱代表一般骨幹、SS2D、Transformer 的權重位元。讀出端固定 W8，全部使用原來的 A8 矩陣輸入。每區只使用一種編碼方法。",
        "",
        "T 是原版的區域碼表。O 在原方向增加取整與倍率搜尋。X 可翻轉整組的碼表，並且另存一個方向位元。Y 從每組索引的和還原方向。qa 系列使用相同的 2,048 人校準池與 8 回合的整數倍率學習。預設 mixed 代表 qa 的 Y，供檢查研究方法。",
        "",
        "| 目錄 | 四區代號 | 模型 bytes |",
        "|---|---|---:|",
    ]
    for name, k in variants().items():
        rows.append(f"| `weights/{name}` | `{k}` | {records[k]['model_bytes']:,} |")
    rows.extend(
        [
            "",
            "在 RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 與 NumPy 1.26.4 驗證。執行以下指令檢查全部版本，或指定一份權重。",
            "",
            "```bash",
            "sha256sum --check --quiet SHA256SUMS",
            "python -B mirror_verify.py",
            "python -B infer.py --weights weights/w3_y --verify",
            "```",
            "",
            "本套件隨附自己的解碼器。於載入時在 CPU 解包並確定碼表方向，GPU 使用 INT8 矩陣和原有的整數運算。",
            "",
            "## 執行",
            (OUT / "m04-3338/README.md").read_text().split("## 執行", 1)[1],
        ]
    )
    return "\n".join(rows)


def operator():
    main = (PROJECT / "integer_ops.py").read_text()
    target = "from bitstorage import decode_groups, load_fields"
    if main.count(target) != 1:
        raise ValueError("Update the adapter to match the base runtime")
    return main.replace(
        target,
        "from bitstorage import load_fields\nfrom mirror_codec import decode_groups",
    )


def check_files(dest, records):
    if (dest / "integer_ops.py").read_text() != operator() or {
        f.name for f in (dest / "weights").iterdir()
    } != set(variants()):
        raise ValueError("Unexpected packaged runtime")
    for path in dest.glob("*.py"):
        if path.name == "integer_ops.py":
            continue
        base = SOURCE if path.name.startswith("mirror_") else PROJECT
        if digest(path) != digest(base / path.name):
            raise ValueError("Different inference script")
    for name, k in variants().items():
        member = dest / "weights" / name
        payload = records[k]["payload_sha256"]
        actual = {f.name: digest(f) for f in member.iterdir()}
        if (
            actual != {f.name: digest(f) for f in (ROOT / "packed" / k).iterdir()}
            or actual["weights.bin"] != payload
            or sum(
                f.stat().st_size for f in member.iterdir() if f.name != "fixture.json"
            )
            != records[k]["model_bytes"]
        ):
            raise ValueError(("Changed weights", name))


@torch.inference_mode()
def audit(dest):
    batch = scenarios(TAG)
    compiled, cache, results = {}, {}, {}
    with decoding():
        for name in variants():
            row = single_pass(TAG, dest / "weights" / name, batch, compiled, cache)
            if any(v[0] for v in row["scans"]):
                raise ValueError("Extreme-input test exceeded state range")
            results[name] = row
            print(name, row["torch_op_count"], len(row["kernels"]), flush=True)
    receipt(
        ROOT / "precision.json",
        {
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cases": results,
            "triton_cubin": compiled,
        },
    )


def main():
    records = verify()["records"]
    verify_bundle("m04-3338", OUT)
    if set(variants().values()) != set(records):
        raise ValueError("Model list differs")
    final = OUT / NAME
    archive = NAME + "-adaptive.zip"
    if not final.exists() and not (OUT / archive).exists():
        with TemporaryDirectory(dir=OUT) as work:
            temp = Path(work)
            stage = temp / NAME
            stage.mkdir()
            for file in (OUT / "m04-3338").glob("*.py"):
                if file.name != "integer_ops.py":
                    copyfile(file, stage / file.name)
            (stage / "integer_ops.py").write_text(operator())
            for name in ("mirror_codec.py", "mirror_verify.py"):
                copyfile(SOURCE / name, stage / name)
            for name, k in variants().items():
                copytree(ROOT / "packed" / k, stage / "weights" / name)
            (stage / "README.md").write_text(instructions(records))
            check_files(stage, records)
            audit(stage)
            listing = "".join(
                f"{digest(f)}  {f.relative_to(stage)}\n"
                for f in sorted(stage.rglob("*"))
                if f.is_file()
            )
            (stage / "SHA256SUMS").write_text(listing)
            with ZipFile(
                temp / archive, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as z:
                for file in sorted(stage.rglob("*")):
                    if file.is_file():
                        z.write(file, file.relative_to(temp))
            verify_bundle(NAME, temp)
            stage.rename(final)
            (temp / archive).rename(OUT / archive)
    check_files(final, records)
    print(archive, verify_bundle(NAME, OUT))
    checksums(OUT)


if __name__ == "__main__":
    main()
