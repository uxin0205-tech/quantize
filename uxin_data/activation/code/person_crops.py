"""Project all predictions back to original COCO images, then crop every detected person."""

import contextlib
import io
import os
import sys
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import act_plan as p
from final06 import system_eval as se


def prepare(name):
    folder = p.WORK / "detectors" / name
    scores = p.read(folder / "scores.json")
    source = p.sha(folder / "boxes.json")
    assert scores["predictions"]["boxes"] == source and scores["inference"] == p.sha(
        folder / "proof.json"
    )
    assert p.read(folder / "proof.json")["design"]["qms"] == p.QMS["s16"]
    rows = p.read(folder / "boxes.json")
    assert len(rows) == scores["metrics"]["person_boxes"]
    assert min(r["score"] for r in rows) >= 0.25 and {
        r["category_id"] for r in rows
    } == {1}
    assert all(a["image_id"] <= b["image_id"] for a, b in pairwise(rows))
    out = folder / "person"
    _, sc, _ = se.scoring()
    if not out.is_dir():
        with TemporaryDirectory(dir=folder) as tmp:
            sc.OUT = Path(tmp) / "person"
            sc.OUT.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                # The COCO API adds segmentation, area, ID and crowd fields to
                # its arguments. Preserve the original rows for the RGB crops.
                sc.evaluate(
                    p.read(folder / "boxes.json"),
                    se.BASE,
                    False,
                    0.25,
                    len(rows),
                    source,
                )
            sc.OUT.rename(out)
    rec = p.read(out / (se.BASE + "-scores.json"))
    assert rec["source_sha"] == source
    assert p.sha(out / (se.BASE + "-matches.npz")) == rec["matches_sha"]
    assert rec["annotations_sha"] == p.sources()["instances"]
    for metric in ("AP", "AP50", "AP75"):
        assert abs(rec["result"][metric] - scores["metrics"]["person_" + metric]) < 1e-7
    dest = p.WORK / "coco/crops" / name
    p.write(p.WORK / "coco/detections" / name / "boxes.json", rows)
    if not (dest / "proof.json").exists():
        # Keep the original RGB sampler and coordinate conversion. Only replace
        # its B1-specific detection loader with the checked batch results above.
        with (
            patch.object(se, "HERE", p.WORK / "coco"),
            patch.object(se, "boxes_for", lambda det: rows if det == name else None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            se.prepare(name)
    proof = p.read(dest / "proof.json")
    assert proof["profile"] == name and proof["n"] == len(rows)
    assert proof["rgb"] == p.sha(dest / "rgb.npy")
    assert (
        proof["geometry"] == p.sha(dest / "geometry.npz") and proof["boxes"] == source
    )
    assert proof["source"] == p.sha(p.WORK / "coco/sources.json")
    if name == "input8":
        prior = p.read(p.SYS / "crops/c6ptq/proof.json")
        for k in ("n", "rgb", "geometry", "boxes"):
            assert proof[k] == prior[k]
    print(
        p.current(),
        name,
        len(rows),
        "RGB crops and both person evaluators agree",
        flush=True,
    )


if __name__ == "__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    info = se.lock()
    assert info == p.read(p.SYS / "sources.json")
    p.write(p.WORK / "coco/sources.json", info)
    for name in sys.argv[1:]:
        prepare(name)
