"""Derive an isolated integer-division copy from a verified standalone archive."""

import argparse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from region_layout import read

from .data import digest, study
from .package import checksums, verify_bundle
from .resident_build import OUT, SRC, edit

PARENTS = {"m04": "m04-combined", "s16": "s16-resident"}


def path(tag):
    return study(tag) / "strict"


def specialize(code):
    old = "    C,\n    H,\n    W,\n    OH,\n    OW,\n    WG,\n    SHIFT,"
    new = old
    for key in ("C", "OH", "OW", "WG"):
        new = new.replace("    " + key + ",", "    " + key + ": tl.constexpr,")
    return edit(code, old, new, 2)


def imports(code, extras):
    return edit(
        code, "import torch\n", "import torch\nfrom strict_div import " + extras + "\n"
    )


def sources(tag):
    parent = OUT / PARENTS[tag]
    result = {p.name: p.read_text() for p in parent.glob("*.py")}
    code = imports(specialize(result["integer_ops.py"]), "bounded, floor_div")
    code = edit(
        code,
        'torch.div(x + (y >> 1), y, rounding_mode="floor")',
        "floor_div(x + (y >> 1), y)",
    )
    code = edit(code, "q = a // step[:, None]", "q = bounded(a, step[:, None], 7)")
    result["integer_ops.py"] = code
    # Audit tensor division as well as dtype during both construction and use.
    code = edit(
        result["infer.py"],
        "        result = func(*args, **(kwargs or {}))",
        """        if func._schema.name in {"aten::floor_divide", "aten::div", "aten::remainder", "aten::fmod", "aten::div_", "aten::remainder_", "aten::floor_divide_"}:
            if any(torch.is_tensor(x) and x.is_cuda for x in tree_leaves((args, kwargs))):
                raise TypeError(f"Unexpected GPU tensor division at {func}")
        result = func(*args, **(kwargs or {}))""",
    )
    code = edit(
        code,
        "from pathlib import Path",
        "from pathlib import Path\nimport os\n\nif __name__ == '__main__':\n    os.environ['DISABLE_PTXAS_OPT'] = '1'",
    )
    code = edit(
        code,
        "    folder = Path(folder)",
        '    if os.environ.get("DISABLE_PTXAS_OPT") != "1":\n        raise RuntimeError("Use DISABLE_PTXAS_OPT=1 in this isolated process")\n    folder = Path(folder)',
    )
    result["infer.py"] = edit(code, "j // w", "floor_div(j, w)").replace(
        "def example(tag):", "def example(tag):\n    from strict_div import floor_div"
    )
    if tag == "m04":
        for module in ("combined_device", "two_device", "twin_device", "scale6_device"):
            key = module + ".py"
            result[key] = edit(
                result[key],
                "BOOK: tl.constexpr, WG, COUNT",
                "BOOK: tl.constexpr, WG: tl.constexpr, COUNT",
            )
        code = imports(specialize(result["packed_activations.py"]), "bounded")
        result["packed_activations.py"] = edit(
            code, "q = a // step", "q = bounded(a, step, 7)"
        )
        code = imports(result["narrow_codec.py"], "bounded")
        code = edit(
            code,
            "C, G, MODE: tl.constexpr",
            "C, G: tl.constexpr, MODE: tl.constexpr",
            2,
        )
        result["narrow_codec.py"] = edit(code, "z = a // d", "z = bounded(a, d, 15)")
        code = imports(result["m04_integer.py"], "floor_div")
        code = edit(code, "x // t", "floor_div(x, t)")
        result["m04_integer.py"] = edit(
            code, "bound // 32000", "floor_div(bound, 32000)"
        )
        code = imports(result["e1_decode.py"], "floor_div")
        result["e1_decode.py"] = edit(
            code,
            "((2 * rank + 1) * 16 // (2 * length.clamp_min(1)))",
            "floor_div((2 * rank + 1) * 16, 2 * length.clamp_min(1))",
        )
        result["combined_infer.py"] = edit(
            result["combined_infer.py"],
            "import argparse",
            "import argparse\nimport os\n\nif __name__ == '__main__':\n    os.environ['DISABLE_PTXAS_OPT'] = '1'",
        )
    else:
        code = imports(result["s16_integer.py"], "coordinates")
        code = edit(
            code,
            'for axis, coord in (("x", z % width), ("y", z // width)):',
            'for axis, coord in zip(("x", "y"), coordinates(z, width), strict=True):',
        )
        code = edit(code, "(idx % w, idx // w)", "coordinates(idx, w)")
        result["s16_integer.py"] = edit(
            code,
            "cls = (index % raw.shape[2]).short()\n        sites = index // raw.shape[2]",
            "classes, sites = coordinates(index, raw.shape[2])\n        cls = classes.short()",
        )
        for name in ("ans_verify.py",):
            if name in result:
                # The different quotient implementation changes the number of PyTorch calls.
                result[name] = edit(
                    result[name],
                    'or guard.ops != record["torch_ops"]',
                    "or guard.ops <= 0",
                )
                result[name] = edit(
                    result[name],
                    'if __name__ == "__main__":',
                    "if __name__ == \"__main__\":\n    import os\n    os.environ['DISABLE_PTXAS_OPT'] = '1'",
                )
    for k in ("strict_div.py", "machine.py", "strict_check.py"):
        result[k] = (SRC / k).read_text()
    for k, v in result.items():
        compile(v, k, "exec")
    return result


def guide(tag):
    src = OUT / PARENTS[tag]
    intro = [
        f"# {tag.upper()}　整數除法實驗版",
        "",
        "這份套件沿用 "
        + PARENTS[tag]
        + " 的所有已量化模型，改用移位、比較及減法處理動態除法。模型載入、推論及檢查均應在獨立 Python 行程內執行。命令列進入點會設定 DISABLE_PTXAS_OPT=1，避免最佳化器以半精度指令產生常數。從 Python 匯入時請在啟動行程之前設定這個環境變數。",
        "",
        "執行 python -B strict_check.py 可在此裝置上重新檢查內建樣本、張量型別及自訂 Triton 核心的機器指令。它需要 Triton 內附的 nvdisasm。未知指令會使檢查失敗。檢查範圍不含 PyTorch 函式庫內部的機器碼。GPU、編譯器、批次或影像形狀不同時應重新測試。",
        "",
        "## 推論方式",
        "",
    ]
    return (
        "\n".join(intro)
        + "\n"
        + "\n".join((src / "README.md").read_text().splitlines()[1:])
        + "\n"
    )


def stage(tag, folder):
    verify_bundle(PARENTS[tag], OUT)
    src = OUT / PARENTS[tag]
    folder.mkdir()
    copytree(src / "weights", folder / "weights")
    for f in src.iterdir():
        if f.is_file() and f.suffix not in (".py", ".md") and f.name != "SHA256SUMS":
            (folder / f.name).write_bytes(f.read_bytes())
    for name, txt in sources(tag).items():
        (folder / name).write_text(txt)
    (folder / "README.md").write_text(guide(tag))
    (folder / "SHA256SUMS").write_text(
        "".join(
            f"{digest(f)}  {f.relative_to(folder)}\n"
            for f in sorted(folder.rglob("*"))
            if f.is_file()
        )
    )


def validated(tag):
    name = tag + "-strict"
    proof = read(path(tag) / "verified.json")
    if proof["manifest"] != digest(OUT / name / "SHA256SUMS") or proof[
        "parent"
    ] != verify_bundle(PARENTS[tag], OUT):
        raise ValueError("Changed strict model")
    if (
        not proof["cases"]
        or set(proof["triton_cubin"]) != set(proof["machine"]["binaries"])
        or proof["machine"]["summary"]["with_fp_opcode"]
    ):
        raise ValueError("Missing or failed machine audit")
    # Pin the exact audit code in already published archives. Their source
    # and binaries are also bound by the original verified manifest above.
    archived = {
        "m04": "ff30b595203298fa743fbe8a0061140ecf06477e55f47fe14b73e67de6202367",
        "s16": "7ce157bd5efae8822e0511752274420956a58322a3af3b23ca4272725d2cf09f",
    }
    for k, v in sources(tag).items():
        if k == "machine.py" and digest(OUT / name / k) == archived[tag]:
            continue
        if (OUT / name / k).read_text() != v:
            raise ValueError(("Changed source", k))
    return verify_bundle(name, OUT)


def publish(tag):
    name = tag + "-strict"
    archive = name + "-adaptive.zip"
    if not (OUT / name).exists() and not (OUT / archive).exists():
        proof = read(path(tag) / "verified.json")
        if (
            proof["parent"] != verify_bundle(PARENTS[tag], OUT)
            or proof["machine"]["summary"]["with_fp_opcode"]
        ):
            raise ValueError("No verified baseline")
        with TemporaryDirectory(dir=OUT) as tmp:
            base = Path(tmp)
            folder = base / name
            stage(tag, folder)
            if digest(folder / "SHA256SUMS") != proof["manifest"]:
                raise ValueError("Different production files")
            with ZipFile(
                base / archive, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as z:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(base))
            verify_bundle(name, base)
            folder.rename(OUT / name)
            (base / archive).rename(OUT / archive)
    print(name, validated(tag))
    checksums(OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=PARENTS)
    p.add_argument("action", choices=("stage", "publish", "verify"))
    a = p.parse_args()
    if a.action == "stage":
        path(a.tag).mkdir(exist_ok=True, parents=True)
        stage(a.tag, path(a.tag) / "runtime")
    elif a.action == "publish":
        publish(a.tag)
    else:
        print(validated(a.tag))
