"""Check the published package against raw scores and write a content manifest."""

import argparse
import json
import re
from html.parser import HTMLParser
from subprocess import check_output
from xml.etree import ElementTree
from zipfile import ZipFile

import act_plan as p
import act_records as a
import assemble_results as s
import numpy as np
from activation_page import VIEWS
from PIL import Image

PROVENANCE = p.OUT / "provenance.json"


class Local(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "a" and "href" in values:
            self.links.append(values["href"])


def links():
    raw = (p.OUT / "index.html").read_text()
    html = Local()
    html.feed(raw)
    for path, urls in [(p.OUT / "index.html", html.links)] + [
        (f, re.findall(r"\]\(([^)]+)\)", f.read_text())) for f in p.OUT.rglob("*.md")
    ]:
        for u in urls:
            target = u.split("#")[0]
            if target:
                assert (path.parent / target).is_file(), (path, u)
    payload = json.loads(
        raw.split('<script type="application/json" id="data">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    assert payload["meta"] == p.read(p.OUT / "experiment.json")
    assert len(payload["plots"]) == len(VIEWS)
    assert len(payload["factorial"]) == len(s.enabled()) * 25
    assert len(payload["group_costs"]) == 20
    assert len(payload["range_check"]) == 5


def documents():
    for book, n in (("figures", len(VIEWS)), ("tables", 7)):
        data = check_output(["pdfinfo", str(p.OUT / (book + ".pdf"))], text=True)
        assert int(re.search(r"Pages:\s+(\d+)", data)[1]) == n
    for stem in VIEWS:
        root = p.OUT / "figures" / stem
        ElementTree.parse(root.with_suffix(".svg"))
        with Image.open(root.with_suffix(".png")) as im:
            assert im.width == 1800
            im.verify()
    with Image.open(p.OUT / "ap_table.png") as im:
        im.verify()
    with ZipFile(p.OUT / "tables.xlsx") as z:
        assert z.testzip() is None
        n = sum(f.startswith("xl/worksheets/") for f in z.namelist())
        assert n >= 20
    return n


def verify_rows():
    meta = p.read(p.OUT / "experiment.json")
    scores = p.rows(s.T / "all_pairs.csv")
    unique = {(r["detector"], r["pose"]) for r in scores}
    assert len(unique) == len(scores) == meta["pose_runs"] and unique == set(
        s.experiments(s.enabled())
    )
    assert all(int(r["images"]) == 5000 for r in scores)
    assert len(p.rows(s.T / "joints.csv")) == 21 * len(scores)
    assert len(p.rows(s.T / "sports_frames.csv")) == 2 * len(scores)
    assert sum(int(r["boxes"]) for r in scores) == meta["persons"]
    assert p.sources() == meta["source"]
    truth = {(r["detector"], r["pose"]): r for r in scores}
    for b, row in zip(p.BITS, p.rows(s.T / "range_check.csv"), strict=True):
        key = (f"uniform{b}", f"range{b}")
        base = (key[0], f"grouped{b}")
        packed = (key[0], f"compact{b}")
        assert (
            row["literal_AP"] == truth[base]["AP"]
            and row["range_AP"] == truth[key]["AP"]
        )
        assert row["compact_AP"] == truth[packed]["AP"]
        assert (
            row["compact_bpv"] == row["literal_bpv"]
            and int(row["compact_clipped"]) == 0
        )
        assert row["boxes"] == truth[base]["boxes"] == truth[key]["boxes"]
        assert int(row["matched_limit"]) <= 32767 * 127
        if b >= 7:
            assert (
                p.read(a.dest(*key))["raw"]
                == p.read(a.dest(*base))["raw"]
                == p.read(a.dest(*packed))["raw"]
            )
    costs = p.rows(s.T / "group_costs.csv")
    assert {(int(r["bits"]), int(r["max_group"])) for r in costs} == {
        (b, n) for b in p.BITS for n in (16, 8, 4, 2)
    }
    for r in costs:
        b, n = int(r["bits"]), int(r["max_group"])
        k = (f"uniform{b}", f"grouped{b}" if n == 16 else f"g{n}a{b}")
        assert k == (r["detector"], r["pose"]) and r["AP"] == truth[k]["AP"]
        sites = p.read(a.dest(*k))["sites"]
        assert {t["bits"] for t in sites} == {b} and max(t["group"] for t in sites) == n
        assert a.totals(sites)["ideal_bpv"] == float(r["ideal_bpv"])
    for r in p.rows(s.T / "factorial.csv"):
        k = s.pair(r["scope"], int(r["yolo_bits"]), int(r["pose_bits"]))
        assert k == (r["detector"], r["pose"])
        for field in a.AP:
            assert r[field] == truth[k][field]
    for r in p.rows(s.AUDIT / "predictions.csv"):
        key = r["detector"], r["pose"]
        assert p.sha(a.record(*key)) == r["result"]
        assert p.sha(a.dest(*key)) == r["pairs"]
        assert r["matches"] == p.sha(a.folder(*key) / "s16-m04-matches.npz")
        for field in a.AP:
            assert float(truth[key][field]) == p.read(a.record(*key))["result"][field]
    equal = p.rows(p.OUT / "results.csv")
    assert equal == [
        r for r in p.rows(s.T / "equal_width.csv") if r["scope"] == meta["primary"]
    ]
    assert [int(r["bits"]) for r in equal] == list(p.BITS)
    assert all(float(r["same_width_pct"]) == 100 for r in equal)
    matrix = p.rows(s.T / "pose_matrix.csv")
    layout = {}
    for r, mat in zip(equal, matrix, strict=True):
        b = int(r["bits"])
        assert mat["MambaPose A" + str(b)] == r["AP"]
        z = p.read(a.dest(r["detector"], r["pose"]))
        y = p.read(a.target(r["detector"]))
        assert z["n"] == int(r["boxes"]) == a.detector(r["detector"])["person_boxes"]
        for name, source, n in (("YOLO", y, 152), ("MambaPose", z, 63)):
            rows = source["sites"]
            assert {t["bits"] for t in rows} == {b} and sum(
                t["kind"] == "input" for t in rows
            ) == n
            current = {
                (t["kind"], t["region"], t["site"], t["group"], t["step_bits"])
                for t in rows
            }
            assert current == layout.setdefault(name, current)
    # Exact reference scores, full projection and all 11,008 integer poses.
    row = p.read(a.record(*a.ORIGINAL))
    old = p.read(p.PRIOR / "results/ptq.json")
    assert (
        row["result"] == old["result"]
        and row["outputs"] == old["audit"]["outputs_sha256"]
    )
    with (
        np.load(a.dest(*a.ORIGINAL).with_suffix(".npz")) as x,
        np.load(p.PRIOR / "raw/ptq.npz") as y,
    ):
        assert sorted(x.files) == sorted(y.files)
        for k in x.files:
            np.testing.assert_array_equal(x[k], y[k])
    return meta


def files():
    return {
        str(f.relative_to(p.OUT)): p.sha(f)
        for f in sorted(p.OUT.rglob("*"))
        if f.is_file() and f != PROVENANCE and "__pycache__" not in f.parts
    }


def check_readme(results):
    lines = (
        (p.OUT / "README.md")
        .read_text()
        .replace("**", "")
        .replace("−", "-")
        .splitlines()
    )
    numeric = [
        [t.strip() for t in line[1:-1].split("|")]
        for line in lines
        if re.match(r"^\| A[4-8] ", line)
    ]
    assert len(numeric) == 20
    rr = p.rows(s.T / "range_check.csv")
    for i, (r, cost) in enumerate(zip(results["results"], rr, strict=True)):
        left, right, objects, step = numeric[i::5]
        assert {line[0] for line in (left, right, objects, step)} == {f"A{r['bits']}"}

        def numbers(fields, r=r):
            return [f"{r[key]:.4f}" for key in fields.split()]

        assert (
            left[1:5] == numbers("AP AP50 AP75 delta")
            and left[-1] == numbers("original_delta")[0]
        )
        if i:
            assert left[5] == f"[{r['low_95']:.4f}, {r['high_95']:.4f}]"
        assert right[1:4] == numbers("yolo_only_AP pose_only_AP AP")
        assert right[-1] == f"{r['arms']:.2f}%"
        assert objects[1:] == numbers(
            "person_AP ball_AP bat_AP bbat_ball_AP bbat_bat_AP mlb_ball_AP"
        )
        assert step[1:4] == [
            f"{float(cost[f]):.4f}" for f in ("literal_AP", "range_AP", "compact_AP")
        ]
        assert float(step[-1].removesuffix("%")) == round(
            float(cost["extended_pct"]), 4
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--write",
        action="store_true",
        help="Record the checked files and dependencies.",
    )
    opt = cli.parse_args()
    assert __debug__
    results = verify_rows()
    check_readme(results)
    sheets = documents()
    fileset = files()
    dets = {}
    for scope in p.SCOPES:
        for name in p.conditions(scope):
            f = a.target(name)
            dets[name] = {
                "inference": p.sha(f),
                "scores": p.sha(f.with_name("scores.json")),
                "sports": p.sha(a.sport(name)),
                "crops": p.sha(a.crop_dir(name) / "proof.json"),
            }
    if opt.write:
        anchors = [
            "sources.json",
            "probe-input.json",
            "probe-uniform.json",
            "coco/sources.json",
            "sensitivity/design.json",
            "sensitivity/selection.json",
            "grouping/design.json",
            "grouping/selection.json",
            "paths/design.json",
            "paths/selection.json",
        ]
        source = [
            "integer_ops.py",
            "s16_integer.py",
            "m04_integer.py",
            "score_integer.py",
            "adaptive/narrow_m04.py",
            "adaptive/strict_div.py",
            "adaptive/graph_replay.py",
            "final06/pose_reader.py",
            "final06/system_eval.py",
            "final06/system_pose.py",
            "final06/system_detect.py",
            "study27/resampling.py",
        ]
        item = {
            "inputs": results["source"],
            "runs": results["pose_runs"],
            "people": results["persons"],
            "cache": {k: p.sha(p.WORK / k) for k in anchors},
            "engine": {k: p.sha(p.ENGINE / k) for k in source},
            "detectors": dets,
            "files": fileset,
        }
        p.write(PROVENANCE, item, mutable=True)
    proof = p.read(PROVENANCE)
    links()
    assert proof["detectors"] == dets
    assert proof["files"] == fileset and proof["inputs"] == results["source"]
    assert all(p.sha(p.WORK / k) == v for k, v in proof["cache"].items())
    assert all(p.sha(p.ENGINE / k) == v for k, v in proof["engine"].items())
    print(
        "Verified",
        len(fileset),
        "files,",
        sheets,
        "worksheets,",
        results["pose_runs"],
        "full runs and all main widths",
    )


if __name__ == "__main__":
    main()
