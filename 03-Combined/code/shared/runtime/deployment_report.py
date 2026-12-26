"""Build the self-contained profile comparison from measured M04 results only."""

import argparse
import csv
import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .cross_samples import Crowd, comparisons, interval, source
from .deployment_profiles import BRANCH, measured, plans, verify_single
from .m04_paired import DRAWS, SEED, N, bootstrap
from .w8_limits import attach_limits


@cache
def coco(root, key):
    doc = read(root / "formal" / key / "coco/scores.json")
    details = doc["results"]
    if (details["images"], details["crops"]) != (N, 104125):
        raise ValueError("Wrong formal crop count")
    scans = details["scan_saturations_updates"]
    if sum(q for _, q in scans) != 847872 * 104125 or any(c for c, _ in scans):
        raise ValueError(("Review SS2D states", key))
    sample = bootstrap(key, root)
    if sample["seed"] != SEED or len(sample["draws"]) != DRAWS:
        raise ValueError("Bootstrap variants differ")
    if "crop_ids" not in doc and not doc.get("case", "").endswith("/packed/" + key):
        raise ValueError("Expected a checked COCO weight case or batch receipt")
    return sample, details["scores"], doc.get("crop_ids")


@cache
def timing(branch):
    return read(branch / "benchmark.json")


def observations(item, preview):
    sample, ap, cohort = coco(*item.formal)
    if sample["payload_sha256"] != item.config["payload"]:
        raise ValueError(("Wrong archived model", item.id))
    test = source(item.test)
    video = source(item.test.with_name(item.test.name.removesuffix("test") + "video"))
    val = source(item.test.with_name(item.test.name.removesuffix("test") + "val"))
    label = item.source
    for d in (test, val, video):
        scans = d["scan_saturations_updates"][label]
        if sum(q for _, q in scans) != 847872 * d["people"] or any(s for s, _ in scans):
            raise ValueError(("Incomplete transfer", item.id))
        if item.group not in ("resident", "inputs") and (
            d["bundles"].get(item.package) != verify_single(item.package)
            or d["policies"][label][:2] != [item.package, item.name]
        ):
            raise ValueError(("Different transfer model", item.id))
    arm = video["drift"]["w8"][label]
    a = test["groups"]["all"]["scores"][label]
    if (arm["arm_points"], arm["confident_arm_points"]) != (4828, 4632):
        raise ValueError("Different arm population")
    perf = (
        {}
        if preview and not (item.branch / "benchmark.json").is_file()
        else measured(item, timing(item.branch))
    )
    return (
        {
            **item.describe(),
            "AP": ap["AP"],
            "AP50": ap["AP .5"],
            "AP75": ap["AP .75"],
            "medium": ap["AP (M)"],
            "large": ap["AP (L)"],
            "val": val["groups"]["all"]["scores"][label]["PCK10"],
            "test": a["PCK10"],
            "strict": a["PCK05"],
            "switch": a["switch_pct"],
            **{
                g: t["scores"][label]["PCK10"]
                for g, t in test["groups"].items()
                if g != "all"
            },
            "p95": arm["arm_p95_px"],
            "over10": arm["arm_over10"],
            "confident": arm["confident_arm_over10"],
            "original": video["drift"]["original"][label]["arm_p95_px"],
            **perf,
        },
        sample,
        (
            cohort,
            sample["membership"],
            test["rgb_sha256"],
            video["rgb_sha256"],
            val["rgb_sha256"],
        ),
    )


def available(v):
    branch, k = v.formal
    return (branch / "paired_draws" / (k + ".json")).is_file() and (
        v.test / "results.json"
    ).is_file()


def check_cross(items, samples, pck):
    n = 0
    for i, a in enumerate(items):
        for j, b in enumerate(items[:i]):
            if b.formal == a.formal and (
                not np.array_equal(pck[i], pck[j])
                or not np.array_equal(samples[i], samples[j])
            ):
                raise ValueError(("Different scores for re-encodings", a.id, b.id))
    folders = {v.test for v in items}
    intervals = comparisons(pck)
    for folder in folders:
        positions = {v.source: i for i, v in enumerate(items) if v.test == folder}
        for r in source(folder).get("paired", {}).values():
            a, b = r["candidate"], r["control"]
            if a in positions and b in positions:
                x = interval(intervals, positions[a], positions[b])
                if not np.allclose(x, r["paired_percentile_95"], rtol=0, atol=1e-9):
                    raise ValueError(("PCK mismatch", a, b))
                n += 1
    return intervals, n


@cache
def export_stats(folder, name):
    """Measure an actual self-contained export, including its runtime and fixture."""
    from zipfile import ZipFile

    from .data import digest
    from .export_profile import export

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "single.zip"
        root, sha = export(folder, name, path)
        with ZipFile(path) as archive:
            spec = json.loads(archive.read(root + "/fixtures.json"))
            model = spec["profiles"][name]["weight"]
            if (
                spec["default"] != name
                or set(spec["profiles"]) != {name}
                or set(spec["files"]) != {model}
                or sum(k.endswith(".qms") for k in archive.namelist()) != 1
                or root + "/library_codec.py" not in archive.namelist()
                or sha != digest(path)
            ):
                raise ValueError("Invalid standalone export")
        return path.stat().st_size, sha


def attach_streams(rows, preview):
    """Accept a strict export only after checking the three inference inputs."""
    from .library_package import NAME, OUT, inventory, verified

    folder = OUT / NAME
    if preview and not folder.exists():
        return
    verify_single(NAME)
    verified(folder)
    weights, profiles, aliases, modes = inventory()
    identities = {}
    for r in rows:
        name = aliases[r["id"]]
        item = profiles[name]
        key = item["weight"]
        index = read(weights[key] / "index.json")
        inputs, features = modes.get(item["mode"], ("a8_a8_a8_a8", None))
        keydata = (index["payload_sha256"], inputs, features or "int32")
        if (
            keydata != (r["payload"], r["inputs"], r["features"])
            or r["weight"] != weights[key].name
            or identities.setdefault(keydata, name) != name
        ):
            raise ValueError(("Ambiguous stream profile", name, r["id"]))
        size = (folder / "models" / (key + ".qms")).stat().st_size
        n, sha = export_stats(folder, name)
        r.update(
            stream_profile=name, stream_bytes=size, archive_bytes=n, archive_sha256=sha
        )
    if not preview and set(identities.values()) != set(profiles):
        raise ValueError("Unmatched stream profiles")


def assemble(preview=False):
    items = [v for v in plans(available=preview) if not preview or available(v)]
    if (
        len({v.id for v in items}) != len(items)
        or items[0].id != "resident/w8"
        or (not preview and len(items) != 132)
    ):
        raise ValueError("Missing profiles")
    scores = []
    rows = []
    cohort = set()
    crop_hashes = set()
    groups = defaultdict(dict)
    eq = {}
    for item in items:
        row, sample, membership = observations(item, preview)
        reference = eq.setdefault(item.formal, item.id)
        row["same"] = reference
        scores.append(sample["draws"])
        rows.append(row)
        if membership[0] is not None:
            crop_hashes.add(membership[0])
        cohort.add(membership[1:])
        groups[item.test][item.id] = item.source
    if len(cohort) != 1 or len(crop_hashes) > 1:
        raise ValueError("Cohort changed across experiments")
    attach_streams(rows, preview)
    scores = np.array(scores)
    test = Crowd()
    for folder, profiles in groups.items():
        test.gather(folder, profiles)
    pck = test.resample([v.id for v in items])
    intervals, n = check_cross(items, scores, pck)
    data = {
        "preview": preview,
        "limits": attach_limits(rows, scores, pck),
        "rows": rows,
        "distinct": len(eq),
        "groups": list(BRANCH),
        "seed": SEED,
        "draws": DRAWS,
        "matched_test": n,
        "images": N,
        "people": len(test.order),
        "points": {g: v["points"] for g, v in test.reference["groups"].items()},
        "source": list(next(iter(cohort))),
        "recorded_crop_order": sorted(crop_hashes),
        "archives": {x.package: verify_single(x.package) for x in items},
    }
    bounds = {"AP": comparisons(scores), "test": intervals}
    # The full precision CSV is the source of truth for very small differences.
    data["bounds"] = {k: np.round(b, 7).tolist() for k, b in bounds.items()}
    return data, bounds


def paired_rows(rows, bounds):
    for i, a in enumerate(rows):
        for j, b in enumerate(rows[:i]):
            pair = {"candidate": a["id"], "control": b["id"]}
            for name, values in bounds.items():
                lo, hi = interval(values, i, j)
                pair[name + "_delta"] = a[name] - b[name]
                pair[name + "_low95"] = lo
                pair[name + "_high95"] = hi
            yield pair


def render(data, out):
    s = Path(__file__).with_name("deployment.html").read_text()
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    if s.count("__REPORT_DATA__") != 1:
        raise ValueError("Invalid template")
    with (out / "m04-deployment.html").open("x") as f:
        f.write(s.replace("__REPORT_DATA__", raw))


def export(path, preview):
    if preview and path.resolve() == (PROJECT / "docs").resolve():
        raise ValueError("Use a new scratch folder for an incomplete preview")
    path.mkdir(parents=True, exist_ok=True)
    data, bands = assemble(preview)
    rows = data["rows"]
    with TemporaryDirectory(dir=path) as temp:
        stage = Path(temp)
        render(data, stage)
        for label, entries in (
            ("profiles", rows),
            ("pairs", list(paired_rows(rows, bands))),
        ):
            with (stage / f"m04-deployment-{label}.csv").open(
                "x", encoding="utf-8-sig", newline=""
            ) as f:
                cols = list(dict.fromkeys(k for row in entries for k in row))
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(entries)
        if any((path / p.name).exists() for p in stage.iterdir()):
            raise FileExistsError("Existing deployment reports")
        for p in stage.iterdir():
            (path / p.name).hardlink_to(p)
    print(
        len(rows),
        "profiles,",
        data["distinct"],
        "formal runs,",
        len(bands["AP"]),
        "cross-study contrasts,",
        data["matched_test"],
        "reconciled test comparisons",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    export(a.out, a.preview)
