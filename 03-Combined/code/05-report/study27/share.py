"""Export study summaries, verified step receipts and figures, excluding raw model files."""

import argparse
import csv
import io
from collections import Counter

from final06.protocol import ROOT, read, sha, write

from . import catalog, figures
from .control import OUT, current

SHARE = OUT / "share"
Y = "01-YOLO"
M = "02-MambaPose"
C = "03-Combined"
DATA = SHARE / C / "data" / "1227"


def text_file(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def save_table(path, rows):
    if not rows:
        raise ValueError(("No data", path))
    names = list(dict.fromkeys(k for row in rows for k in row))
    out = io.StringIO()
    writer = csv.DictWriter(out, names, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        if any(isinstance(v, (list, dict, tuple)) for v in r.values()):
            raise ValueError(("Flatten nested fields explicitly", path))
        writer.writerow(r)
    text_file(path, "\ufeff" + out.getvalue())


def write_figure(category, key, svg):
    text_file(SHARE / category / "figures" / (key + ".svg"), svg)


def export_design():
    p = read(catalog.ITINERARY)
    design = read(OUT / "diagnostics.json")
    if (
        design["plan"] != sha(catalog.ITINERARY)
        or design["document"] != sha(ROOT / "study27/DIAGNOSTICS.md")
        or any(sha(ROOT / "study27" / k) != v for k, v in p["plans"].items())
        or any(
            sha(OUT / k) != p[v]
            for k, v in (
                ("protocol.json", "yolo"),
                ("pose/intended.json", "mamba_design"),
                ("ochuman/audit.json", "external_audit"),
            )
        )
    ):
        raise ValueError("Plan, comparison or input changed")
    doc = {
        "system": read(OUT / "protocol.json")["system"],
        "protocols": {**p["plans"], "DIAGNOSTICS.md": design["document"]},
        "itinerary": design["plan"],
        "jobs": p["n"],
        "stages": [
            {"id": key, "title": cfg["title"], "steps": len(cfg["jobs"])}
            for key, cfg in p["phases"].items()
        ],
        "studies": {
            key: {
                "sha256": sha(OUT / (key + ".json")),
                "data": read(OUT / (key + ".json")),
            }
            for key in (
                "protocol",
                "neck/pilot",
                "pose/intended",
                "ochuman/audit",
                "neck/baseball/sources",
                "diagnostics",
            )
        },
        "training_ledger_sha256": sha(OUT / "train-plan.json"),
        "scoring_ledger_sha256": sha(OUT / "score-plan.json"),
    }
    write(DATA / "plan.json", doc)


def progress(complete):
    rows = catalog.inventory(complete)
    save_table(DATA / "jobs.csv", rows)
    end = max(x["ended"] for x in rows if x.get("ended"))
    updated = end if complete else current()
    write(
        DATA / "status.json",
        {
            "complete": complete,
            "updated": updated,
            "last_completed": end,
            "total": len(rows),
            "counts": dict(Counter(x["status"] for x in rows)),
            "jobs_sha256": sha(DATA / "jobs.csv"),
            "plan_sha256": sha(DATA / "plan.json"),
        },
        mutable=True,
    )


def basic():
    bindings = read(OUT / "rtl/binding-yolo.json")
    refs = read(OUT / "rtl/binding-reference.json")
    audit = read(OUT / "neck/audit.json")
    fits = audit["fits"]
    b = {x["profile"]: x for x in bindings}
    if (
        len(b) != 15
        or not all(x["same_rom"] for x in refs)
        or any(b[r["tag"]]["qms"] != r["qms"] for r in fits)
    ):
        raise ValueError("Unidentified lookup table profile")
    items = []
    for r in fits:
        items.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "tag",
                        "arm",
                        "seed",
                        "steps",
                        "matrix_count",
                        "train_weight",
                        "train_step",
                    )
                },
                **{f"holdout_nmse_{i}": v[0] for i, v in enumerate(r["curves"])},
                **r["totals"],
                "qms_bytes": r["qms_bytes"],
                "qms": r["qms"],
                "identical_rom": b[r["tag"]]["same_rom"],
                "rom_sha256": b[r["tag"]]["sha256"],
                "fit_sha256": r["fit"],
            }
        )
    save_table(SHARE / Y / "data/fusion-fit.csv", items)
    write_figure(Y, "fusion-fit", figures.fusion_fit(fits))
    initial = read(OUT / "pose/grids.json")
    if len(initial) != 6 or any(sum(g["histogram"]) != g["count"] for g in initial):
        raise ValueError("Incorrect starting code frequencies")
    write(SHARE / M / "data/grid-start.json", initial)
    write_figure(M, "grid-spacing", figures.spacing(initial))
    audit_pose = OUT / "pose/audit.json"
    if audit_pose.exists():
        curves = []
        for f in read(audit_pose)["fits"]:
            signature = OUT / "pose/fits" / (f["tag"] + ".json")
            if (
                sha(signature) != f["fit_sha"]
                or read(signature)["training"]["epochs"] != f["epochs"]
            ):
                raise ValueError(("Different fitting record", f["tag"]))
            for epoch, metrics in enumerate(f["epochs"]):
                curves.append(
                    {
                        **{k: f[k] for k in ("tag", "arm", "seed", "check", "fit_sha")},
                        "epoch": epoch,
                        **metrics,
                    }
                )
        plot = figures.pose_curve(curves)
        save_table(SHARE / M / "data/grid-epochs.csv", curves)
        write_figure(M, "grid-epochs", plot)
    hardware = read(OUT / "rtl/evidence.json")
    write(DATA / "fpga.json", hardware)
    write_figure(C, "fpga", figures.hardware(hardware))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final", action="store_true", help="Require all experiment jobs"
    )
    args = parser.parse_args()
    export_design()
    basic()
    progress(args.final)
    print(read(DATA / "status.json"))


if __name__ == "__main__":
    main()
