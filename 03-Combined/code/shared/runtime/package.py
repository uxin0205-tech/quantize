"""Publish independently loadable, integer-only ZIPs with checksums."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from package_delivery import sha
from region_layout import REGIONS, ROOT
from region_package import REGION_NAMES, TIER_NAMES, package

from .data import study
from .selection import verify_ledgers


def guide(tag, cases):
    spec = verify_ledgers(tag)
    original = (ROOT / "docs" / (tag + ".md")).read_text().strip().split("\n\n")
    env = original[1][original[1].index("測試機為") :]
    content = "\n\n".join(original[2:-1]).replace("weights/mixed", "weights/balanced")
    names_by_tier = {**TIER_NAMES, "small": "極限版"}
    how_many = {2: "兩個", 3: "三個"}[len(cases)]
    lines = [
        original[0] + "（特徵分布校準）",
        "",
        f"本包提供{how_many}獨立模型，預設使用平衡版。下表順序為{REGION_NAMES[tag]}。每區的矩陣權重只有一種儲存位元與碼表格式。",
        "",
        "| 版本 | 位元 | 方法代號 | 矩陣平均位元 | 含索引及模型查表 |",
        "|---|---|---|---:|---:|",
    ]
    tables = set()
    for tier, row in cases.items():
        ms = [row["policy"][z] for z in REGIONS[tag]]
        names = " / ".join(ms)
        widths = " / ".join(str(spec["methods"][m]["bits"]) for m in ms)
        tables.update(
            m
            for z, m in zip(REGIONS[tag], ms, strict=True)
            if isinstance(spec["methods"][m].get("codebook", {}).get(z), list)
        )
        lines.append(
            f"| {names_by_tier[tier]} `weights/{tier}` | {widths} | {names} | {row['matrix_mean_bits']:.3f} | {row['model_bytes']:,} bytes |"
        )
    lines.extend(
        [
            "",
            "方法代號對應各模型 index.json 內的 region_policy。倍率為有號整數，所有矩陣離線打包為固定位數。載入時計算用的碼值展開為 INT8，矩陣位元減少代表縮小檔案，無法直接推算速度或顯存。",
        ]
    )
    if tables:
        lines.extend(
            [
                "",
                "使用非均勻整數碼表的代號為 "
                + "、".join(sorted(tables))
                + "。其他區使用均勻有號碼。",
            ]
        )
    if tag == "s16":
        lines.extend(
            [
                "",
                "硬體輸入為原始 RGB 位元組。運算使用分組 INT8 與 INT16 尺度、Q11 中間值和較寬的整數累加器。權重、偏差和輸出沒有浮點欄位。兩個頭都保留原始類別數與幾何解碼。",
            ]
        )
    elif tag == "m04":
        lines.extend(
            [
                "",
                "輸入為已依人物框裁切的 RGB 位元組。模型以動態分組的 INT8 輸入與 INT16 尺度做矩陣乘法，使用 Q13 定點中間值、INT16 遞迴狀態及 INT32 或 INT64 中間運算。輸出是 INT16 座標和分數及 INT8 選格。要使用極限版，請指定 `--weights weights/small`。",
            ]
        )
    lines.extend(
        [
            "",
            env,
            "",
            '在本目錄執行 `sha256sum --check --quiet SHA256SUMS`。以下指令會載入預設版，指定精簡版時在命令末尾加上 `--weights weights/compact`，或在 Python 內傳入 `Path("weights/compact")`。',
            "",
            content,
        ]
    )
    return "\n".join(lines) + "\n"


def verify_bundle(tag, out):
    dest = out / tag
    z = out / (tag + "-adaptive.zip")
    files = [p for p in sorted(dest.rglob("*")) if p.is_file()]
    with ZipFile(z) as bundle:
        expected = [str(p.relative_to(out)) for p in files]
        if bundle.namelist() != expected or bundle.testzip() is not None:
            raise ValueError("ZIP inventory")
        for name, p in zip(expected, files, strict=True):
            if bundle.read(name) != p.read_bytes():
                raise ValueError("ZIP mismatch")
    manifest = dest / "SHA256SUMS"
    hashes = [f"{sha(p)}  {p.relative_to(dest)}" for p in files if p != manifest]
    if manifest.read_text().splitlines() != hashes:
        raise ValueError("File inventory")
    return sha(z)


def publish(tag, out):
    sel = verify_ledgers(tag)
    out.mkdir(exist_ok=True, parents=True)
    archive = tag + "-adaptive.zip"
    if not (out / tag).is_dir() and not (out / archive).exists():
        with TemporaryDirectory(dir=out) as folder:
            work = Path(folder)
            package(tag, work, study=study(tag), guide=guide)
            verify_bundle(tag, work)
            (work / tag).rename(out / tag)
            (work / archive).rename(out / archive)
    digest = verify_bundle(tag, out)
    for tier, row in sel["chosen"].items():
        if sha(out / tag / "weights" / tier / "weights.bin") != row["payload_sha256"]:
            raise ValueError("ZIP selected payload")
    checksums(out)
    print(archive, digest, flush=True)


def checksums(out):
    zips = sorted(out.glob("*-adaptive.zip"))
    listing = "".join(f"{sha(p)}  {p.name}\n" for p in zips)
    file = out / "SHA256SUMS"
    if file.exists() and any(
        x not in listing.splitlines() for x in file.read_text().splitlines()
    ):
        raise ValueError("A published ZIP differs")
    if not file.exists() or file.read_text() != listing:
        with TemporaryDirectory(dir=out) as folder:
            tmp = Path(folder) / "checksums"
            tmp.write_text(listing)
            tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    p.add_argument("--out", type=Path, default=ROOT / "release_adaptive")
    a = p.parse_args()
    publish(a.tag, a.out)
