"""Exercise single-profile ZIPs outside the research code and compare real RGB batches."""

import argparse
import hashlib
import sys
from ast import literal_eval
from pathlib import Path
from subprocess import PIPE, run
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from region_layout import ROOT, read, write

from .data import digest, study
from .export_profile import select
from .package import verify_bundle
from .resident_build import OUT
from .resident_measure import real_batch
from .stream_package import verified

CASES = {
    "m04": (
        "w6467",
        "w6467_feature",
        "w5447",
        "w5447_both",
        "w3338",
        "large3338",
        "w2338",
        "half2228",
        "pair2228",
        "switch2228",
    ),
    "s16": ("balanced", "compact", "research"),
}
FIELDS = {
    "m04": {"xy": "int16", "score": "int16", "selected": "int8"},
    "s16": {"pose": "int16", "detect": "int16"},
}


def invoke(folder, *args, script="stream_infer.py"):
    result = run(
        [sys.executable, "-B", script, *args],
        cwd=folder,
        check=True,
        stdout=PIPE,
        text=True,
    )
    return result.stdout.strip()


def exact(tag, x, y, count):
    checks = {}
    with np.load(x, allow_pickle=False) as a, np.load(y, allow_pickle=False) as b:
        if set(a) != set(b) or set(a) != set(FIELDS[tag]):
            raise ValueError("Output array names changed")
        for k, dtype in FIELDS[tag].items():
            left, right = a[k], b[k]
            if (
                len(left) != count
                or left.dtype.name != dtype
                or right.dtype != left.dtype
                or not np.array_equal(left, right)
            ):
                raise ValueError(("Inconsistent deployment output", k))
            checks[k] = {
                "shape": list(left.shape),
                "dtype": dtype,
                "sha256": hashlib.sha256(left.tobytes()).hexdigest(),
            }
    return checks


def exercise(tag, label, folder, dest, path, count):
    name, files = select(folder, label)
    archive = dest / (name + ".zip")
    invoke(folder, "--profile", label, "--out", archive, script="export_profile.py")
    with TemporaryDirectory() as t, ZipFile(archive) as z:
        # Check every path and byte against the independent in-memory selection
        # before extracting locally. Never import the research package in a child.
        if z.namelist() != [name + "/" + k for k in sorted(files)] or any(
            z.read(name + "/" + k) != data for k, data in files.items()
        ):
            raise ValueError("Different ZIP instance")
        z.extractall(t)
        root = Path(t) / name
        new = read(root / "fixtures.json")
        old = read(folder / "fixtures.json")
        if (
            new["default"] != label
            or new["profiles"] != {label: old["profiles"][label]}
            or len(new["files"]) != 1
            or (root / "export_profile.py").exists()
        ):
            raise ValueError("Profile not isolated")
        fixture = Path(t) / "fixture.json"
        invoke(root, "--verify", "--graph", "--report", fixture)
        proof = read(fixture)
        if (
            set(proof["profiles"]) != {label}
            or not proof["graph"]
            or proof["profiles"][label]["outputs"]
            != old["profiles"][label]["output_sha256"]
            or proof["manifest"] != digest(root / "SHA256SUMS")
        ):
            raise ValueError("Published example mismatch")
        original, single = (Path(t) / f"{n}.npz" for n in ("all", "one"))
        common = ("--input", path, "--audit", "--batch", "8", "--out")
        a = invoke(folder, "--profile", label, *common, original)
        b = invoke(root, "--graph", *common, single)
        for output, file in ((a, original), (b, single)):
            if output.splitlines()[-1] != f"{label} {count} samples {file}":
                raise ValueError("Wrong batch or profile")
        if tag == "m04":
            first = a.splitlines()[0]
            if not first.startswith("SS2D counts ") or first != b.splitlines()[0]:
                raise ValueError(("Different scan counters", a, b))
            scans = literal_eval(first.removeprefix("SS2D counts "))
            if (
                len(scans) != 4
                or any(n or total <= 0 for n, total in scans)
                or sum(total for _, total in scans) != 847872 * count
            ):
                raise ValueError("Scan accounting mismatch")
        outputs = exact(tag, original, single, count)
        weight = next(iter(new["files"]))
        return {
            "file": archive.name,
            "sha256": digest(archive),
            "archive_bytes": archive.stat().st_size,
            "model_bytes": (root / "models" / (weight + ".qms")).stat().st_size,
            "fixture": proof,
            "result": outputs,
            "cli": b.removesuffix(" " + str(single)),
        }


def main(tag, library=False):
    if library:
        if tag != "m04":
            raise ValueError("The additional catalogue is only available for M04")
        from . import library_package

        name = library_package.NAME
        cases = ("two_bit_tri2", "inputs_range16", "twin_qh", "twin_reshared", "six_b")
        destination = "library"
        library_package.verified(OUT / name)
    else:
        name, cases, destination = tag + "-stream", CASES[tag], tag
        verified(tag, OUT / name)
    folder = OUT / name
    package = verify_bundle(name, OUT)
    x, source = real_batch(tag)
    if (
        source != read(study(tag) / "strict/verified.json")["real_input_sha256"]
        or len(x) != 11
    ):
        raise ValueError("Sample order changed")
    rgb = x.cpu().numpy()
    # This archive predates 06. Its CLI is fixed to 640 columns. Only for
    # this archive comparison, use the central window of the 672-wide frames.
    # The 06 B1 release consumes the full frame and is verified separately.
    target = tuple(read(folder / "fixtures.json")["input"])
    source_shape = list(rgb.shape[1:])
    if tag == "s16" and rgb.shape[1:] == (3, 384, 672) and target == (3, 384, 640):
        rgb = rgb[..., 16:-16]
    if rgb.shape[1:] != target:
        raise ValueError(("Unexpected archive input", rgb.shape, target))
    rgb = np.ascontiguousarray(np.concatenate([rgb, rgb[:8][::-1]]))
    deploy = ROOT / "deploy"
    deploy.mkdir(exist_ok=True)
    if (deploy / destination).exists():
        raise FileExistsError(deploy / destination)
    with TemporaryDirectory(dir=deploy) as tmp:
        tmp = Path(tmp)
        path = tmp / "rgb.npy"
        np.save(path, rgb, allow_pickle=False)
        dest = tmp / destination
        dest.mkdir()
        results = {}
        for label in cases:
            row = exercise(tag, label, folder, dest, path, len(rgb))
            results[label] = row
            print("Verified", label, row["archive_bytes"], row["cli"], flush=True)
        write(
            dest / "verified.json",
            {
                "tag": tag,
                "source": source,
                "original_shape": source_shape,
                "archive_shape": list(target),
                "archive": package,
                "source_cli": digest(folder / "stream_infer.py"),
                "batch": 8,
                "count": len(rgb),
                "input": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "cases": results,
            },
        )
        files = sorted(dest.iterdir())
        (dest / "SHA256SUMS").write_text(
            "".join(f"{digest(f)}  {f.name}\n" for f in files)
        )
        dest.rename(deploy / destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(CASES))
    p.add_argument("--library", action="store_true")
    args = p.parse_args()
    main(args.tag, args.library)
