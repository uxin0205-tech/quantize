"""Build static inference scripts from the verified product and activation kernels."""

import argparse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .ans_package import OUT, SRC
from .data import digest, study
from .package import checksums, verify_bundle


def edit(code, old, new, n=1):
    if code.count(old) != n:
        raise ValueError(("Kernel template changed", old))
    return code.replace(old, new)


def kernels(code, inputs):
    """Keep both kernel bodies byte-identical apart from the weight reads."""
    code = edit(
        code,
        "    WG,\n    SHIFT,\n    G: tl.constexpr,",
        "    WG,\n    SHIFT,\n    WB: tl.constexpr,\n    BOOK: tl.constexpr,\n    G: tl.constexpr,",
        2,
    )
    code = edit(
        code,
        "w = tl.load(Q + widx, mask, 0).to(tl.int32)",
        "w = read_weight(Q, widx, mask, WB, BOOK)",
    )
    code = edit(
        code,
        "w = tl.load(Q + widx).to(tl.int32) * tl.where(mult < 0, -mult, mult * 16)",
        "w = read_weight(Q, widx, idx < SIZE, WB, BOOK) * tl.where(mult < 0, -mult, mult * 16)",
    )
    if inputs:
        code = edit(
            code,
            "from integer_ops import Product, _digits, recode",
            "from integer_ops import Product, _digits, recode\nfrom resident_codec import read_weight",
        )
        code = edit(
            code,
            "        op.shift,\n        op.g,",
            "        op.shift,\n        op.wbits,\n        op.wbook,\n        op.g,",
        )
    else:
        code = edit(
            code,
            "from bitstorage import decode_groups, load_fields",
            "from bitstorage import load_fields\nfrom resident_codec import attach, decode_groups, read_weight",
        )
        code = edit(
            code,
            "                self.shift,\n                self.g,",
            "                self.shift,\n                self.wbits,\n                self.wbook,\n                self.g,",
            2,
        )
        start = code.index("        if direction is not None:")
        finish = code.index("        self.g = width", start)
        if 'data["mult"]' not in code[start:finish]:
            raise ValueError("Unexpected directional packing")
        code = (
            code[:start]
            + "        size = attach(self, data, size, direction)\n"
            + code[finish:]
        )
        start = code.index(
            '        if (\n            data["tail"].size', code.index("class Product:")
        )
        finish = code.index("        self.frac =", start)
        if "self.wg = self.q.shape" not in code[start:finish]:
            raise ValueError("Unexpected weight initialization")
        code = code[:start] + code[finish:]
    compile(code, "packed_kernel", "exec")
    return code


def manual(src, tag):
    lines = (src / "README.md").read_text().splitlines()
    lines[0] = f"# {tag.upper()} 的低位元 GPU 常駐權重"
    lines[1:1] = [
        "",
        "整數 rANS 還原的是打包後的索引。載入時在 CPU 檢查矩陣。低位元索引留在 GPU，乘法核心按需要擷取碼值，在暫存器內還原有號整數權重。W8 仍使用原來的有號位元組。這不會改變權重、分區、位元或定點運算順序。",
        "",
        "此版本需要自己的 integer_ops.py 與 resident_codec.py。請保留同一個套件內的程式。切換版本時，先用內建影像檢查輸出。顯存節省是相對於量化參數全部展開到 INT8 的版本，與整體執行速度及推論暫存用量分開看待。",
    ]
    return "\n".join(lines) + "\n"


def generated(tag):
    parent = tag + "-ans"
    verify_bundle(parent, OUT)
    src = OUT / parent
    result = {
        "integer_ops.py": kernels((src / "integer_ops.py").read_text(), False),
        "resident_codec.py": (SRC / "resident_codec.py").read_text(),
        "README.md": manual(src, tag),
    }
    if tag == "m04":
        result["packed_activations.py"] = kernels(
            (src / "packed_activations.py").read_text(), True
        )
    return result


def verify_files(tag, dest):
    src = OUT / (tag + "-ans")
    expected = generated(tag)
    for name, s in expected.items():
        if (dest / name).read_text() != s:
            raise ValueError(("Device script changed", name))
    for f in src.rglob("*"):
        if (
            f.is_file()
            and f.name not in {*expected, "SHA256SUMS"}
            and digest(f) != digest(dest / f.relative_to(src))
        ):
            raise ValueError(("Changed payload or interface", f))


def prepare(tag, dest):
    expected = generated(tag)
    copytree(
        OUT / (tag + "-ans"),
        dest,
        ignore=lambda _dir, paths: [
            n for n in paths if n in {*expected, "SHA256SUMS", "__pycache__"}
        ],
    )
    for name, s in expected.items():
        (dest / name).write_text(s)
    verify_files(tag, dest)
    listing = "".join(
        f"{digest(f)}  {f.relative_to(dest)}\n"
        for f in sorted(dest.rglob("*"))
        if f.is_file()
    )
    (dest / "SHA256SUMS").write_text(listing)


def stage(tag):
    folder = study(tag) / "resident"
    folder.mkdir(exist_ok=True)
    target = folder / "runtime"
    if target.exists():
        verify_files(tag, target)
        return target
    with TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp) / "test"
        prepare(tag, dest)
        dest.rename(target)
    return target


def publish(tag):
    from .resident_report import checked

    checked(tag)
    name = tag + "-resident"
    archive = name + "-adaptive.zip"
    source = stage(tag)
    if not (OUT / name).exists() and not (OUT / archive).exists():
        with TemporaryDirectory(dir=OUT) as tmp:
            path = Path(tmp)
            copytree(source, path / name)
            verify_files(tag, path / name)
            with ZipFile(
                path / archive, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as z:
                for f in sorted((path / name).rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(path))
            verify_bundle(name, path)
            (path / name).rename(OUT / name)
            (path / archive).rename(OUT / archive)
    verify_files(tag, OUT / name)
    if digest(source / "SHA256SUMS") != digest(OUT / name / "SHA256SUMS"):
        raise ValueError("Deployment differs from the GPU-tested build")
    print(archive, verify_bundle(name, OUT))
    checksums(OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    p.add_argument("action", choices=("stage", "publish"))
    opts = p.parse_args()
    if opts.action == "stage":
        print(stage(opts.tag))
    else:
        publish(opts.tag)
