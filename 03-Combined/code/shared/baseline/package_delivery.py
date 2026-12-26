"""Assemble independent offline inference folders plus small ZIPs with the recommended models."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
CASES = {
    "s16": {"mixed": "mix18", "w8": "data8", "compact": "mix30"},
    "m04": {"mixed": "mix30", "w8": "clean_data"},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(tag, out):
    files = ["infer.py", "integer_ops.py", "bitstorage.py", tag + "_integer.py"]
    if tag == "m04":
        files.append("e1_decode.py")
    dest = out / tag
    dest.mkdir(parents=True)
    for name in files:
        copyfile(ROOT / name, dest / name)
    copyfile(ROOT / "docs" / (tag + ".md"), dest / "README.md")
    for key, v in CASES[tag].items():
        folder = ROOT / "runs" / tag / ("packed_" + v)
        assert (folder / "fixture.json").is_file()
        header = json.loads((folder / "index.json").read_text())
        if header["model"] != tag or header["payload_sha256"] != sha(
            folder / "weights.bin"
        ):
            raise ValueError(folder)
        copytree(folder, dest / "weights" / key)
    archive = out / (tag + "-mixed.zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=6) as zipfile:
        for path in sorted(dest.rglob("*")):
            rel = path.relative_to(dest)
            if not path.is_file() or (
                rel.parts[0] == "weights" and rel.parts[1] != "mixed"
            ):
                continue
            zipfile.write(path, path.relative_to(out))
    with ZipFile(archive) as archive_file:
        if archive_file.testzip() is not None:
            raise ValueError("CRC failed")
        for name in archive_file.namelist():
            if archive_file.read(name) != (out / name).read_bytes():
                raise ValueError(name)
    print(archive.name, archive.stat().st_size, sha(archive))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "release")
    dest = parser.parse_args().out
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "delivery"
        for name in CASES:
            package(name, out)
        listing = [
            f"{sha(f)}  {f.relative_to(out)}"
            for f in sorted(out.rglob("*"))
            if f.is_file()
        ]
        (out / "SHA256SUMS").write_text("\n".join(listing) + "\n")
        if dest.exists():
            raise FileExistsError(dest)
        out.rename(dest)


if __name__ == "__main__":
    main()
