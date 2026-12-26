"""Ship a self-contained integer GPU decoder for the five M04 operating points."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from triton.runtime.jit import JITFunction

from infer import IntegersOnly, example
from infer import digest as output_digest
from region_layout import read, write

from .combined_data import (
    MAIN,
    MODES,
    NAME,
    NAMES,
    PAIRED,
    ROOT,
    RUNTIME,
    SINGLE,
    WEIGHTS,
    deployed,
    metadata,
    reference,
    validate_plan,
    weight_files,
)
from .data import digest
from .m04_data import TAG, receipt
from .package import checksums, verify_bundle
from .precision import file_types, intermediate, scenarios
from .resident_build import OUT, SRC, edit
from .resident_measure import matrices, real_batch, recorded
from .scale6_measure import extract as single_extract
from .scale6_package import operator
from .twin_measure import extract as paired_extract


def operand_kernel():
    src = (OUT / "m04-resident/packed_activations.py").read_text()
    src = edit(
        src,
        "from resident_codec import read_weight",
        "from combined_device import read_combined as read_pair",
    )
    src = edit(
        src,
        "        w = read_weight(Q, widx, mask, WB, BOOK)\n        mult = tl.load(MULT + widx // WG, mask, 0).to(tl.int32)",
        "        w, mult = read_pair(Q, MULT, widx, mask, WB, BOOK, WG, N * K)",
    )
    src = edit(
        src,
        "        mult = tl.load(MULT + widx // WG).to(tl.int32)\n        w = read_weight(Q, widx, idx < SIZE, WB, BOOK) * tl.where(mult < 0, -mult, mult * 16)",
        "        w, mult = read_pair(Q, MULT, widx, idx < SIZE, WB, BOOK, WG, C * R * R)\n        w = w * tl.where(mult < 0, -mult, mult * 16)",
    )
    return src


def scripts():
    files = {p.name: p.read_text() for p in (OUT / "m04-3338").glob("*.py")}
    files["infer.py"] = edit(files["infer.py"], 'else "mixed"', 'else "w5447"')
    files["integer_ops.py"] = edit(
        operator(),
        "from scale6_device import attach, decode_groups, read_pair",
        "from combined_device import attach, decode_groups, read_combined as read_pair",
    )
    files["packed_activations.py"] = operand_kernel()
    for module in (
        "resident_codec",
        "two_device",
        "two_codec",
        "scale6_device",
        "scale6_codec",
        "twin_device",
        "twin_codec",
        "combined_device",
        "combined_infer",
        "narrow_codec",
        "narrow_m04",
    ):
        files[module + ".py"] = (SRC / (module + ".py")).read_text()
    for name, code in files.items():
        compile(code, name, "exec")
    return files


def guide(settings):
    rows = [
        "# M04　四區整數推論",
        "",
        "預設 w5447_both。前三區為一般骨幹、SS2D、Transformer，第四區為讀出。權重名稱的四個數字即各區的位元數。模型直接從 GPU 上的低位元權重碼計算，沒有浮點層。SS2D 狀態是 INT16。層內重建、定點常數、偏差和累加仍有 INT32 或 INT64。",
        "",
        "Linux、RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1、NumPy。從解壓後的資料夾執行。若使用影像檔需 OpenCV。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B combined_infer.py --verify-all",
        "python -B combined_infer.py --profile w5447_both --audit --input people.npy --out joints.npz",
        "python -B combined_infer.py --profile w2338_lean --audit --input people.npy --out small.npz",
        "```",
        "",
        "輸入為對齊的單人裁切，RGB UINT8，排列為 3 × 256 × 192 或 N × 3 × 256 × 192。輸出 xy 是 1/128 像素單位的 INT16，score 是 1/32768 單位的 INT16，selected 為 0 到 47 的 INT8。輸出檔需用新檔名。Python 中可用 combined_infer.load_model('w5447_both') 取得模型和設定。",
        "",
        "| 權重 | 含表和索引 bytes | 四區方法 |",
        "|---|---:|---|",
    ]
    for w in WEIGHTS:
        row = settings[w + "_base"]
        rows.append(f"| {w} | {row['model_bytes']:,} | {row['key']} |")
    rows.extend(
        [
            "",
            "在權重後加底線和下列模式。base、input 的跨層資料沿用 INT32。其他模式的骨幹和 SS2D 以每 32 個 INT8 配兩個 INT16 表頭，在拆半和抽取最高峰間選擇。Transformer 和讀出以每 32 個 INT16 共用一個移位數。下表是每個人物在指定邊界的累計寫入大小，不代表實際顯存或頻寬。",
            "",
            "| 模式 | 矩陣輸入 | 每人矩陣輸入 bytes | 每人跨層 bytes |",
            "|---|---|---:|---:|",
        ]
    )
    for mode in MODES:
        r = settings["w5447_" + mode]
        rows.append(
            f"| {mode} | {r['inputs'].replace('_', ' / ')} | {r['input_bytes']:,} | {r['boundary_bytes']:,} |"
        )
    return "\n".join(rows) + "\n"


def stage(folder, specs, selected):
    folder.mkdir()
    for name, code in scripts().items():
        (folder / name).write_text(code)
    settings = {}
    for w, spec in specs.items():
        original = weight_files(spec)
        destination = folder / "weights" / w
        if digest(original / "weights.bin") != metadata(w + "_base", spec)["weights"]:
            raise ValueError("Mismatched weight payload")
        copytree(original, destination)
        if set(file_types(destination)) - {"int8", "int16", "uint8", "uint16"}:
            raise TypeError("Stored model contains wider than 16-bit values")
        for m in selected:
            name = w + "_" + m
            row = metadata(name, spec)
            with IntegersOnly():
                model = reference(name, spec)
                pred = model(example(TAG))
            settings[name] = {
                **row,
                "output_sha256": output_digest(pred),
                "scans": model.counts.tolist(),
            }
    write(folder / "profiles.json", {"model": TAG, "settings": settings})
    if set(settings) == set(NAMES):
        (folder / "README.md").write_text(guide(settings))
    sums = "".join(
        f"{digest(f)}  {f.relative_to(folder)}\n"
        for f in sorted(folder.rglob("*"))
        if f.is_file()
    )
    (folder / "SHA256SUMS").write_text(sums)
    return settings


def compare(folder, name, spec, x, compiled, cache):
    ref = reference(name, spec)
    used = set()
    calls = Counter()
    sizes = Counter()
    old = JITFunction.run

    def trace(f, *args, **kwargs):
        kernel = old(f, *args, **kwargs)
        if not kwargs["warmup"]:
            if kernel.hash not in cache:
                sig = hashlib.sha256(kernel.asm["cubin"]).hexdigest()
                if sig not in compiled:
                    compiled[sig] = intermediate(kernel.asm, f.__name__)
                cache[kernel.hash] = sig
            used.add(cache[kernel.hash])
            calls[f.__name__] += 1
        return kernel

    def operands(op, original, a, steps, y):
        if (
            steps.dtype != torch.int16
            or a.dtype not in (torch.uint8, torch.int8)
            or y.dtype != torch.int32
            or a.numel() * 8
            != op.bits
            * (original.numel() if op.bits == 8 else ((original.numel() + 3) // 4 * 4))
        ):
            raise TypeError(
                (
                    "Wrong packed operand",
                    op.name,
                    a.dtype,
                    a.numel(),
                    original.numel(),
                    op.bits,
                )
            )
        sizes["input_bytes"] += a.nbytes + steps.nbytes
        sizes["calls"] += 1

    def features(zone, key, original, block):
        if (
            block.headers.dtype not in (torch.int16, torch.int8)
            or block.codes.dtype not in (torch.int16, torch.int8)
            or original.dtype != torch.int32
        ):
            raise TypeError(("Wide saved values", zone, key))
        sizes["boundary_bytes"] += block.nbytes
        sizes["saves"] += 1

    with IntegersOnly() as guard:
        model, row = deployed(name, folder, operands, features)
        if any(row[k] != v for k, v in metadata(name, spec).items()):
            raise ValueError("Wrong profile")
        source, replica = (ref.net, model.net) if row["features"] else (ref, model)
        with recorded(source) as left, recorded(replica) as right:
            expected = ref(x)
            with patch.object(JITFunction, "run", trace):
                actual = model(x)
        for (k, u), (j, v) in zip(left, right, strict=True):
            if k != j or u.dtype != v.dtype or not torch.equal(u, v):
                raise ValueError(("Mismatched product", k, j))
        if (
            len(left) != 78
            or sizes["calls"] != 78
            or sizes["input_bytes"] != row["input_bytes"] * len(x)
            or sizes["saves"] != 164 * int(bool(row["features"]))
            or sizes["saves"] != calls["_narrow_store"]
            or row["features"]
            and sizes["boundary_bytes"] != row["boundary_bytes"] * len(x)
        ):
            raise ValueError(("Incomplete graph", name, sizes, calls))
        if (
            not torch.equal(ref.counts, model.counts)
            or model.counts[:, 0].any()
            or int(model.counts[:, 1].sum()) != 847872 * len(x)
        ):
            raise ValueError("Unexpected SS2D state")
        observed = output_digest(actual)
        if (
            observed != output_digest(expected)
            or output_digest({k: v[:1] for k, v in actual.items()})
            != row["output_sha256"]
        ):
            raise ValueError("Wrong integer output")
        if (
            not {"_matmul", "_scan_inputs", "_state"}.issubset(calls)
            or sum(
                calls[k]
                for k in ("_packed_product", "_product", "_depth", "_packed_depth")
            )
            != 78
        ):
            raise ValueError(("Kernel calls", calls))
        weights = matrices(
            source, replica, paired_extract if spec[0] == PAIRED else single_extract
        )
    return {
        "key": row["key"],
        "outputs": observed,
        "real": output_digest({k: v[4:] for k, v in actual.items()}),
        "scans": model.counts.tolist(),
        "calls": dict(calls),
        "sizes": dict(sizes),
        "torch_ops": guard.ops,
        "torch_types": sorted(guard.types),
        "elements": sum(u.numel() for _, u in left),
        "weights": weights,
        "kernels": sorted(used),
    }


def audit(folder, specs, selected):
    settings = stage(folder, specs, selected)
    real, sha = real_batch(TAG)
    x = torch.cat((scenarios(TAG), real))
    compiled, cache, cases = {}, {}, {}
    for name, row in settings.items():
        case = compare(folder, name, specs[row["weight"]], x, compiled, cache)
        cases[name] = case
        print("Verified", name, case["elements"], case["sizes"], flush=True)
    return {
        "manifest": digest(folder / "SHA256SUMS"),
        "rgb": sha,
        "batch": len(x),
        "cases": cases,
        "triton_cubin": compiled,
    }


def verified():
    validate_plan()
    data = read(ROOT / "verified.json")
    settings = read(RUNTIME / "profiles.json")["settings"]
    if (
        data["manifest"] != digest(RUNTIME / "SHA256SUMS")
        or data["batch"] != 15
        or set(data["cases"]) != set(NAMES)
        or set(settings) != set(NAMES)
        or data["rgb"] != read(MAIN / "secondary/cli.json")["rgb_sha256"]
        or any(v["floating_operand_types"] for v in data["triton_cubin"].values())
    ):
        raise ValueError("Changed runtime audit")
    for name, case in data["cases"].items():
        if (
            any(settings[name][k] != v for k, v in metadata(name).items())
            or case["elements"] != 15 * 7010824
            or case["weights"]["coefficients"] != 13077468
            or any(x for x, _ in case["scans"])
        ):
            raise ValueError(("Changed model", name))
    for name, code in scripts().items():
        if (RUNTIME / name).read_text() != code:
            raise ValueError(("Changed runtime file", name))
    for w, spec in WEIGHTS.items():
        src = weight_files(spec)
        if {f.name: digest(f) for f in src.iterdir()} != {
            f.name: digest(f) for f in (RUNTIME / "weights" / w).iterdir()
        }:
            raise ValueError(("Archived payload changed", w))
    return verify_bundle(NAME, OUT)


@torch.inference_mode()
def main(action):
    validate_plan()
    ROOT.mkdir(exist_ok=True, parents=True)
    verify_bundle("m04-resident", OUT)
    verify_bundle("m04-3338", OUT)
    if action == "probe":
        specs = {
            "w5447": WEIGHTS["w5447"],
            "w2338": (SINGLE, "nfx6_nfvs_nfvt_w8"),
            "w2228": (PAIRED, "hpx2_hpx2_hpx2_w8"),
        }
        with TemporaryDirectory(dir=ROOT) as t:
            audit(Path(t) / NAME, specs, ("both", "lean"))
        return
    archive = NAME + "-adaptive.zip"
    if action == "publish" and not RUNTIME.exists() and not (OUT / archive).exists():
        for d in (PAIRED, SINGLE):
            if not (d / "finalists.json").is_file():
                raise ValueError("Parent weights must be frozen")
        with TemporaryDirectory(dir=OUT) as tmp:
            base = Path(tmp)
            folder = base / NAME
            data = audit(folder, WEIGHTS, MODES)
            with ZipFile(
                base / archive, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as z:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(base))
            verify_bundle(NAME, base)
            receipt(ROOT / "verified.json", data)
            folder.rename(RUNTIME)
            (base / archive).rename(OUT / archive)
    print(NAME, verified())
    if action == "publish":
        checksums(OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "publish", "verify"))
    main(p.parse_args().action)
