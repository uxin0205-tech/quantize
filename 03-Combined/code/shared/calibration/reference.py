"""Build a standalone comparison for a fixed allocation of weight bits."""

from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from region_layout import ROOT

from .data import digest, study
from .package import checksums, verify_bundle
from .selection import verify_ledgers


def archive(model, tag, keys, intro):
    root = study(model)
    lock = verify_ledgers(model)
    if not tag.startswith(model + "-") or "mixed" not in keys:
        raise ValueError("Missing default comparison")
    out = ROOT / "release_adaptive"
    name = tag + "-adaptive.zip"
    docs = (ROOT / "docs" / (model + ".md")).read_text().strip().split("\n\n")
    if not (out / tag).exists() and not (out / name).exists():
        with TemporaryDirectory(dir=out) as staging:
            work = Path(staging)
            dest = work / tag
            dest.mkdir()
            for src in (out / model).glob("*.py"):
                copyfile(src, dest / src.name)
            lines = list(intro)
            for variant, k in keys.items():
                entry = lock["records"][k]
                copytree(root / "packed" / k, dest / "weights" / variant)
                lines.append(f"* `{k}` 含索引共 {entry['model_bytes']:,} bytes")
            lines.extend(["", "\n\n".join(docs[2:-1])])
            (dest / "README.md").write_text("\n".join(lines) + "\n")
            listing = "".join(
                f"{digest(f)}  {f.relative_to(dest)}\n"
                for f in sorted(dest.rglob("*"))
                if f.is_file()
            )
            (dest / "SHA256SUMS").write_text(listing)
            with ZipFile(
                work / name, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as file:
                for path in sorted(dest.rglob("*")):
                    if path.is_file():
                        file.write(path, path.relative_to(work))
            verify_bundle(tag, work)
            dest.rename(out / tag)
            (work / name).rename(out / name)
    for variant, k in keys.items():
        if (
            digest(out / tag / "weights" / variant / "weights.bin")
            != lock["records"][k]["payload_sha256"]
        ):
            raise ValueError("Changed comparison weights")
    print(name, verify_bundle(tag, out))
    checksums(out)
