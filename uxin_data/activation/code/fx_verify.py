"""Verify all saved designs, COCO outputs, comparison tables, figures and worksheet cells."""

from math import isclose
from subprocess import check_output
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import act_plan as p
import act_records as a
import fx_book
import fx_decompose
import fx_focus
import fx_intervals
import fx_lite
import fx_norm
import fx_pose
import fx_records as r
import fx_regions
import fx_system
import fx_tables
from fx_records import OUT, case
from PIL import Image


def check_csv(name, expected):
    data = p.rows(OUT / (name + ".csv"))
    for item, row in zip(data, expected, strict=True):
        assert set(item) == set(row)
        for k, v in row.items():
            if v is None:
                assert item[k] == ""
            elif isinstance(v, float):
                assert isclose(float(item[k]), v, rel_tol=1e-12, abs_tol=1e-12), (
                    name,
                    k,
                    item[k],
                    v,
                )
            else:
                assert item[k] == str(v), (name, k, item[k], v)
    return len(data)


def audit():
    plans = {
        "pose": [case(b) for b in p.BITS]
        + fx_pose.pairs("fx")
        + fx_pose.pairs("fxcontext"),
        "region": fx_regions.pairs("fxregions"),
        "transformer": fx_focus.pairs("fxfocus"),
        "normalization": fx_norm.pairs("fxnorm"),
        "branch": fx_lite.pairs("fxlite"),
        "combined": fx_pose.pairs("fxdet"),
    }
    pairs = [k for keys in plans.values() for k in keys]
    assert len(pairs) == len(set(pairs)) == 201
    for name, keys in plans.items():
        check_csv(name + "_audit", fx_tables.audit(keys))
    assert all(r.results(k)[0]["images"] == 5000 for k in pairs)
    assert all(r.proof(k)["design"]["qms"] == p.QMS["m04"] for k in pairs)
    for b in p.BITS:
        fx_system.validate(f"fxdet{b}")
    check_csv("pose", fx_tables.fixed())
    check_csv("path_to_a7", fx_tables.path_to_a7())
    check_csv("branches", fx_tables.branch_results())
    check_csv("transformer", fx_tables.focus_results())
    check_csv("normalization", fx_tables.focus_results(norm=True))
    check_csv("normalization_stats", fx_tables.norm_stats())
    check_csv("contrasts", fx_tables.intervals())
    checks = list(fx_tables.identity())
    assert len(checks) == 22 and all(x["identical"] for x in checks)
    check_csv("equivalence", checks)
    check_csv("sites", fx_tables.sites())
    check_csv("scan", (r.row(b, t) for b in p.BITS for t in fx_regions.BOUNDARIES))
    check_csv(
        "region_combinations",
        (item for b in fx_regions.DECISION for item in fx_decompose.factorial_rows(b)),
    )
    check_csv(
        "region_effects",
        (item for b in fx_regions.DECISION for item in fx_decompose.allocation(b)),
    )
    check_csv("detector_deltas", fx_intervals.results())
    for item in p.rows(OUT / "combined.csv") + p.rows(OUT / "branches.csv"):
        key = item["detector"], item["pose"]
        assert key in pairs
        b = int(item["bits"])
        for field in a.AP:
            assert float(item[field]) == r.results(key)[0][field]
        assert float(item["delta"]) == r.diff(key, case(b))["delta"]
    print(
        "Verified",
        len(pairs),
        "pose records,",
        len(pairs) - 5,
        "new runs and",
        sum(r.proof(k)["n"] for k in pairs[5:]),
        "new pose crops.",
    )
    print(
        "SS2D state saturations",
        sum(sum(v[0] for v in r.proof(k)["scans"]) for k in pairs),
    )
    print(
        "Clipped values",
        sum(
            sum(
                v["clipped"] + v.get("branch", {}).get("clipped", 0)
                for v in r.proof(k)["sites"]
            )
            for k in pairs
        ),
    )


def documents():
    tabs = fx_book.sections()
    with ZipFile(OUT / "tables.xlsx") as z:
        assert z.testzip() is None
        root = ET.fromstring(z.read("xl/workbook.xml"))
        assert [v.attrib["name"] for v in root.find("{*}sheets")] == list(tabs)
        for i, (note, heads, rows) in enumerate(tabs.values(), 1):
            data = list(
                ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).find(
                    "{*}sheetData"
                )
            )
            assert data[1][0].findtext("{*}is/{*}t") == note
            assert [v.findtext("{*}is/{*}t") for v in data[2]] == heads
            for row, cells in zip(rows, data[3:], strict=True):
                for value, cell in zip(row, cells, strict=True):
                    if isinstance(value, (int, float)):
                        assert isclose(
                            float(cell.findtext("{*}v")),
                            value,
                            rel_tol=1e-13,
                            abs_tol=1e-13,
                        )
                    else:
                        assert value == cell.findtext("{*}is/{*}t")
    pdf = check_output(["pdfinfo", str(OUT / "figures.pdf")], text=True)
    assert (
        next(v for v in pdf.splitlines() if v.startswith("Pages:")).split()[-1] == "5"
    )
    for key in ("a7", "fx_ap", "fx_ap50", "fx_ap75", "regions"):
        path = OUT / "figures" / key
        ET.parse(path.with_suffix(".svg"))
        with Image.open(path.with_suffix(".png")) as img:
            assert img.width == 1800
            img.verify()
    print(len(tabs), "worksheets checked against CSV, five figures checked.")


if __name__ == "__main__":
    assert __debug__ and p.sources() == p.read(p.WORK / "sources.json")
    assert (
        p.sha(p.OUT / "results.csv")
        == "53a356a592370eaab62b213d5cb22ccb398a5492a1f77cf931738a2bc7595227"
    )
    assert (
        p.sha(p.OUT / "tables/all_pairs.csv")
        == "a154d0af9440827b503d31a26cc5ad82539732a411171ea283dd9744729b705e"
    )
    audit()
    documents()
