"""Package each network with both frozen four-region policies and validate ZIP contents."""

import argparse
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from package_delivery import sha
from region_layout import REGIONS, ROOT, home, read

REGION_NAMES = {
    "s16": "骨幹、特徵融合、Detect、Pose",
    "m04": "一般骨幹、SS2D、Transformer、讀出",
}
TIER_NAMES = {"balanced": "平衡版", "compact": "精簡版"}


def manual(tag, cases):
    original = (ROOT / "docs" / (tag + ".md")).read_text().strip().split("\n\n")
    environment = original[1][original[1].index("測試機為") :]
    if not environment.startswith("測試機為 RTX") or "AP" not in original[-1]:
        raise ValueError("Recheck interface guide structure")
    content = "\n\n".join(original[2:-1]).replace("weights/mixed", "weights/balanced")
    lines = [
        original[0] + "（四區權重）",
        "",
        "此資料夾包含兩份可各自載入的整數模型。預設使用平衡版。位元順序為"
        + REGION_NAMES[tag]
        + "。W 代表均勻量化，C 代表使用訓練輸入的相關性校正取整。兩者使用相同位數的有號整數碼。區內倍率可變，各組位元固定。",
        "",
        "| 版本 | 四區配置 | 矩陣權重平均位元 | 模型資料含索引和查表 |",
        "|---|---|---:|---:|",
    ]
    for tier, row in cases.items():
        policy = " / ".join(row["policy"][z].upper() for z in REGIONS[tag])
        lines.append(
            f"| {TIER_NAMES[tier]} `weights/{tier}` | {policy} | {row['matrix_mean_bits']:.3f} | {row['model_bytes']:,} bytes |"
        )
    lines.extend(
        [
            "",
            environment,
            "",
            '在此目錄執行 `sha256sum --check --quiet SHA256SUMS` 核對所有檔案。下方範例使用預設版。改用精簡版時，在命令末尾加上 `--weights weights/compact`，或在 Python 內傳入 `Path("weights/compact")`。',
            "",
            content,
        ]
    )
    return "\n".join(lines) + "\n"


def package(tag, out, *, study=None, guide=None):
    dest = out / tag
    dest.mkdir(parents=True)
    files = ["infer.py", "integer_ops.py", "bitstorage.py", tag + "_integer.py"]
    if tag == "m04":
        files.append("e1_decode.py")
    for name in files:
        copyfile(ROOT / name, dest / name)
    root = study or home(tag)
    selected = read(root / ("locked.json" if study else "selection.json"))["chosen"]
    for tier, row in selected.items():
        folder = root / "packed" / row["key"]
        header = read(folder / "index.json")
        fixture = read(folder / "fixture.json")
        expected = row["payload_sha256"]
        if (
            sha(folder / "weights.bin") != expected
            or header["region_policy"] != row["policy"]
            or fixture["region_policy"] != row["policy"]
            or fixture["payload_sha256"] != expected
            or header["payload_sha256"] != expected
            or sum(
                f.stat().st_size for f in folder.iterdir() if f.name != "fixture.json"
            )
            != row["model_bytes"]
        ):
            raise ValueError("Measured and deployed artifacts differ")
        allowed = {
            "weights.bin",
            "index.json",
            "fixture.json",
            *header.get("table_checksums", {}),
        }
        if {p.name for p in folder.iterdir()} != allowed:
            raise ValueError("Unexpected package item")
        for name, digest in header.get("table_checksums", {}).items():
            if sha(folder / name) != digest:
                raise ValueError("Table changed")
        copytree(folder, dest / "weights" / tier)
    (dest / "README.md").write_text((guide or manual)(tag, selected))
    listing = [
        f"{sha(p)}  {p.relative_to(dest)}"
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    ]
    (dest / "SHA256SUMS").write_text("\n".join(listing) + "\n")
    z = out / (tag + ("-adaptive.zip" if study else "-regions.zip"))
    paths = [p for p in sorted(dest.rglob("*")) if p.is_file()]
    with ZipFile(z, "x", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in paths:
            bundle.write(path, path.relative_to(out))
    with ZipFile(z) as bundle:
        if bundle.testzip() is not None or len(paths) != len(bundle.namelist()):
            raise ValueError("Archive CRC or count mismatch")
        for path in paths:
            if bundle.read(str(path.relative_to(out))) != path.read_bytes():
                raise ValueError(path)
    print(z.name, z.stat().st_size, sha(z))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "release_regions")
    dest = p.parse_args().out
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "out"
        for tag in REGIONS:
            package(tag, stage)
        files = sorted(stage.glob("*.zip"))
        (stage / "SHA256SUMS").write_text(
            "".join(f"{sha(p)}  {p.name}\n" for p in files)
        )
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)


if __name__ == "__main__":
    main()
