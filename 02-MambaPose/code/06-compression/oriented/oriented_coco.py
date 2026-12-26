"""Exact COCO replay of the published signed-table qa_x archive."""

import argparse
import hashlib
from contextlib import contextmanager
from unittest.mock import patch
from zipfile import ZipFile

from region_layout import ROOT as PROJECT
from region_layout import read

from . import stream_coco
from .data import digest
from .export_profile import export, select
from .m04_data import receipt
from .mirror_data import ROOT
from .oriented_measure import checked
from .oriented_package import DEST, NAME, ORIGINAL, OUT, variants

PROFILE = "qa_x"
FOLDER = OUT / NAME
BUNDLE = PROJECT / "deploy/oriented"
COCO = DEST / "coco"


def scores(label):
    if label != PROFILE:
        raise ValueError("Unexpected profile")
    folder = ROOT / "formal" / variants()[label] / "coco"
    score = read(folder / "scores.json")
    fixture = read(OUT / ORIGINAL / "weights" / label / "fixture.json")
    if score["payload_sha256"] != fixture["payload_sha256"] or score["split"] != "val":
        raise ValueError("Not the archived orientation model")
    return folder


def archive():
    name, files = select(FOLDER, PROFILE)
    path = BUNDLE / (name + ".zip")
    if not path.is_file():
        BUNDLE.mkdir(exist_ok=True, parents=True)
        export(FOLDER, PROFILE, path)
    with ZipFile(path) as z:
        if sorted(z.namelist()) != [name + "/" + k for k in sorted(files)] or any(
            z.read(name + "/" + k) != v for k, v in files.items()
        ):
            raise ValueError("Different signed archive")
    return path, name, files


def isolated(label, stage):
    if label != PROFILE:
        raise ValueError("Unexpected model")
    path, name, files = archive()
    folder = stage / name
    with ZipFile(path) as z:
        for key in files:
            dest = folder / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name + "/" + key))
    return folder


@contextmanager
def signed():
    with patch.multiple(stream_coco, ROOT=COCO, scores=scores, isolated=isolated):
        yield


def confirm():
    with signed():
        report = stream_coco.validate(PROFILE)
    path, _, files = archive()
    fixture = read(OUT / ORIGINAL / "weights" / PROFILE / "fixture.json")
    if (
        hashlib.sha256(files["SHA256SUMS"]).hexdigest() != report["runtime"]
        or report["weights"] != fixture["payload_sha256"]
    ):
        raise ValueError("Different replay artifact")
    return {**report, "archive": digest(path), "zip_bytes": path.stat().st_size}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "verify"))
    args = p.parse_args()
    checked(FOLDER)
    if args.action == "run":
        with signed():
            stream_coco.run(PROFILE, False)
    proof = confirm()
    receipt(BUNDLE / "evidence.json", proof)
    print(PROFILE, proof["results"]["scores"]["AP"], proof["machine"]["kernels"])
