"""Verify all 144 COCO records, figure bundles, workbook, user interface and reported matrices."""

import base64
import json
import math
import re
from subprocess import check_output
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import act_plan as p
import act_records as a
import numpy as np
import width_book
import width_crowd as c
import width_data as d
import width_page
import width_tables as t
from PIL import Image
from width_data import BITS, OUT, key


def items(file):
    return width_page.numeric(file)


def validate_csv(file, expected):
    stored = p.rows(OUT / (file + ".csv"))
    for row, actual in zip(stored, expected, strict=True):
        assert row.keys() == actual.keys()
        for k, x in actual.items():
            if isinstance(x, (float, np.floating)):
                assert math.isclose(float(row[k]), x, rel_tol=1e-10, abs_tol=1e-10), (
                    file,
                    k,
                    x,
                    row[k],
                )
            else:
                assert row[k] == str(x), (file, k, x, row[k])


def records():
    controls = [q for tag in d.GRIDS for q in d.matrix(tag)]
    other = d.w.pairs("widthhw")
    extra = d.static.pairs(d.static.STAGE)
    saved = controls + other + extra
    assert len(saved) == len(set(saved)) == 144
    validate_csv("pose_audit", (d.audit(k) for k in controls + other))
    validate_csv("static_audit", (d.audit(k) for k in extra))
    validate_csv("detectors", d.detector_rows())
    validate_csv("detector_intervals", d.detector_intervals())
    validate_csv(
        "detector_audit",
        (d.detection_audit(y) for s in ("uniform", "input") for y in p.conditions(s)),
    )
    validate_csv("hardware", t.hardware())
    validate_csv("wide_steps", t.diagnostics())
    validate_csv("one_at_a_time", t.paths())
    validate_csv("interaction", (d.allocation(y, m) for y in BITS for m in BITS))
    validate_csv("grids", (d.rows(k, tag) for tag in d.GRIDS for k in d.matrix(tag)))
    for model in ("yolo", "mamba"):
        validate_csv("change_" + model, t.fixed(model))
    validate_csv(
        "paired",
        (
            d.paired(
                (r["detector"], r["pose"]),
                (r["ref_detector"], r["ref_pose"]),
                r["comparison"],
            )
            for r in items("paired")
        ),
    )
    for name, tag in (("selection", "w4x"), ("simple", "slite"), ("literal", "w4s")):
        data = [t.decision(y, m, tag) for y in BITS for m in BITS]
        validate_csv(name, data)
        pairs = d.matrix(tag)
        assert len(set(pairs)) == 25
        for r, k in zip(data, pairs, strict=True):
            assert r["AP"] == d.points(k)["AP"]
            assert r["boxes"] == d.detector(k[0])["person_boxes"]
            assert d.proof(k)["design"]["boxes"] == p.sha(
                a.crop_dir(k[0]) / "proof.json"
            )
            assert all(s["bits"] == r["pose_bits"] for s in d.proof(k)["sites"])
            assert d.cost(k)["wide_sites"] == (10 if name == "simple" else 28)
            assert not r["scan_clips"]
        start = data[0]
        assert start["AP"] == d.points(key(8, 8))["AP"]
        if name != "selection":
            validate_csv(
                "step_check" if name == "literal" else "simple_check",
                (d.check_match(key(y, m), key(y, m, tag)) for y in BITS for m in BITS),
            )
        if name == "literal":
            validate_csv("literal_ap_matrix", t.table_grid(data, "AP"))
            continue
        prefix = "simple_" if name == "simple" else ""
        for f in a.AP:
            validate_csv(prefix + f.lower() + "_matrix", t.table_grid(data, f))
        validate_csv(prefix + "thresholds", t.thresholds(data))
        for j, topic in enumerate(("joints", "sports", "oks")):
            validate_csv(prefix + topic, (r for k in pairs for r in d.details(k)[j]))
        assert all(
            r["max_loss"] > 0.5 or (r["yolo_bits"] >= 7 and r["pose_bits"] >= 7)
            for r in data
        )
    for name, unit in (("YOLO", "uniform7"), ("MambaPose", key(7, 7, "slite"))):
        rows = [z for z in items("layout_a7") if z["network"] == name]
        cost = d.cost(unit)
        assert len(rows) == cost["matrix_sites"] + cost["features"]
        assert sum(z["reuse"] for z in rows) == cost["reused"]
        assert (
            abs(sum(z["encoded_B_per_unit"] for z in rows) - cost["aligned_bytes"])
            < 1e-5
        )
    new = [k for k in saved if k[1].startswith("w") or k[1][:-1] in d.static.TAGS]
    assert len(new) == 94
    assert d.proof(key(7, 7))["raw"] == d.proof(key(7, 7, "slite"))["raw"]
    print(
        len(saved),
        "COCO pairs,",
        len(new),
        "new passes,",
        sum(d.points(k)["boxes"] for k in new),
        "new crops",
    )


def crowd():
    assert c.info()["rgb"] == c.EXPECTED["rgb_sha256"]
    assert p.read(c.VERIFY_FILE)["samples"] == p.sha(c.SAMPLES)
    proofs = {k: c.verify(k) for k in c.KEYS}
    assert len(proofs) == 15
    for rec in items("crowdpose_audit"):
        name = rec["pose"]
        assert rec["raw"] == proofs[name]["raw"] and rec["record"] == p.sha(
            c.stamp(name)
        )
    assert len({proofs[n]["raw"] for n in ("w4s7", "w4x7", "w4n7")}) == 1
    scores = items("crowdpose")
    assert len({(z["pose"], z["subset"], z["threshold"]) for z in scores}) == 90
    for z in scores:
        assert abs(z["hits"] / z["joints"] * 100 - z["PCK"]) < 1e-8
        if z["subset"] == "all":
            assert z["joints"] == 64061
    print("CrowdPose", len(scores), "results,", len(proofs) * 7074, "crops")


def documents(bundle):
    tables = width_book.sections()
    with ZipFile(OUT / "tables.xlsx") as z:
        assert z.testzip() is None
        doc = ET.fromstring(z.read("xl/workbook.xml"))
        assert [s.attrib["name"] for s in doc.find("{*}sheets")] == list(tables)
        for n, (_, fields, rows) in enumerate(tables.values(), 1):
            sheet = ET.fromstring(z.read(f"xl/worksheets/sheet{n}.xml"))
            saved = sheet.find("{*}sheetData")
            assert len(saved) >= len(rows) + 1 and len(saved[-1]) == len(fields)
    html = (OUT / "index.html").read_text()
    data = json.loads(html.split('id="payload">', 1)[1].split("</script>", 1)[0])
    charts = data.pop("charts")
    # JSON object keys are strings even for integer detector widths.
    assert data == json.loads(json.dumps(width_page.dataset()))
    assert set(charts) == set(width_page.CHARTS) and len(charts) == 19
    files = [OUT / "figures.pdf"]
    for k, item in charts.items():
        f = OUT / "figures" / (k + ".svg")
        assert base64.b64decode(item["pic"].split(",")[1]) == f.read_bytes()
        assert (item["title"], item["note"]) == width_page.CHARTS[k]
        ET.parse(f)
        with Image.open(f.with_suffix(".png")) as im:
            assert im.width == 1800
            im.verify()
        files.extend([f, f.with_suffix(".png")])
    assert set(files[1:]) == set((OUT / "figures").iterdir())
    pdf = check_output(["pdfinfo", str(OUT / "figures.pdf")], text=True)
    assert int(re.search(r"Pages:\s+(\d+)", pdf)[1]) == len(charts)
    paths = {str(f.relative_to(OUT)): f for f in sorted(files)}
    dest = OUT / "figures.zip"
    if bundle:
        tmp = dest.with_suffix(".zip.tmp")
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for name, f in paths.items():
                z.write(f, arcname=name)
        tmp.replace(dest)
    with ZipFile(dest) as z:
        assert z.namelist() == list(paths)
        for name, f in paths.items():
            assert z.read(name) == f.read_bytes()
    for url in re.findall(r'<a [^>]*href="([^"#]+)"', html):
        assert (OUT / url).is_file(), url
    packed = p.read(OUT / "packing.json")
    assert packed == p.read(p.WORK / "widths/packing.json")
    assert packed["design"]["code"] == p.sha(p.CODE / "width_pack.py")
    assert packed["design"]["weights"] == p.QMS
    validate_csv("packing", packed["checks"])
    print(
        len(charts),
        "figures,",
        len(tables),
        "worksheets,",
        len(paths),
        "archive files, offline selector and packing proof",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", action="store_true", help="Create figures.zip before checking it."
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    assert p.sources() == p.read(p.WORK / "sources.json")
    records()
    crowd()
    documents(args.bundle)
