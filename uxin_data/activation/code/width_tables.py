"""Tables for the 5x5 comparisons. Every cost includes the associated scale fields."""

import sys

import act_plan as p
import act_records as a
import width_data as d
import width_sweep as w
from width_data import BITS, OUT, cost, diff, key, matrix, points


def write(name, rows):
    path = OUT / (name + ".csv")
    items = list(rows)
    p.table(path, items)
    print(name, len(items), flush=True)


def fixed(model):
    for b in BITS:
        for level in BITS:
            k = key(level, b) if model == "yolo" else key(b, level)
            ref = key(8, b) if model == "yolo" else key(b, 8)
            r = points(k)
            yield dict(
                **d.expand(k),
                fixed_model="MambaPose" if model == "yolo" else "YOLO",
                fixed_bits=b,
                bits=level,
                **{s: r[s] for s in ("AP", "AP50", "AP75", "arms", "wrists", "boxes")},
                reference_AP=points(ref)["AP"],
                **diff(k, ref),
            )


def decision(y, m, profile="w4x"):
    k = key(y, m, profile)
    det = d.detector(k[0])
    m0 = key(8, 8, profile)
    det0 = d.detector(m0[0])
    r = points(k)
    cy = cost(k[0])
    cm = cost(k)
    refy = cost(m0[0])
    refm = cost(m0)
    # Hold the number of people constant when comparing storage, so lost
    # detections cannot be counted as improvements in activation precision.
    boxes = det0["person_boxes"] / det0["images"]
    scale = refy["ideal_bytes"] + boxes * refm["ideal_bytes"]

    def per_frame(field, n=boxes):
        return (cy[field] + n * cm[field]) * 1e-6

    base = diff(k, m0)
    det_changes = {f + "_delta": det[f] - det0[f] for f in d.STANDARD}
    return dict(
        **d.expand(k),
        profile=profile,
        AP=r["AP"],
        AP50=r["AP50"],
        AP75=r["AP75"],
        **base,
        **{f: det[f] for f in d.STANDARD},
        **det_changes,
        max_loss=max(0, -base["delta"], *(-x for x in det_changes.values())),
        arms=r["arms"],
        wrists=r["wrists"],
        boxes=r["boxes"],
        same_bits=int(y == m),
        yolo_MB=cy["ideal_bytes"] * 1e-6,
        pose_MB=cm["ideal_bytes"] * 1e-6,
        ref_crops_per_frame=boxes,
        ideal_MB=per_frame("ideal_bytes"),
        saving_pct=100 * (1 - per_frame("ideal_bytes") / (scale * 1e-6)),
        byte_group_MB=per_frame("aligned_bytes"),
        byte_group_saving_pct=100 * (1 - per_frame("aligned_bytes") / (scale * 1e-6)),
        int8_MB=per_frame("int8_bytes"),
        measured_boxes_ideal_MB=per_frame("ideal_bytes", r["boxes"] / r["images"]),
        yolo_clipped=cy["clipped"],
        pose_clipped=cm["clipped"],
        extended_groups=cm["extended_groups"],
        scan_clips=sum(x[0] for x in d.proof(k)["scans"]),
    )


def table_grid(rows, f):
    t = {(v["yolo_bits"], v["pose_bits"]): v[f] for v in rows}
    assert len(rows) == len(t) == 25
    for y in BITS:
        yield {"YOLO / MambaPose": f"A{y}", **{f"A{b}": t[y, b] for b in BITS}}


def paths():
    for b in BITS:
        both = key(b, b)
        y_only, m_only = key(b, 8), key(8, b)
        yield dict(
            bits=b,
            **{
                part + "_" + field: points(k)[field]
                for part, k in (("yolo", y_only), ("mamba", m_only), ("both", both))
                for field in (*a.AP, "arms", "wrists")
            },
            **{
                tag: v
                for k, part in ((y_only, "yolo"), (m_only, "mamba"), (both, "both"))
                for tag, v in diff(k, key(8, 8), part + "_").items()
            },
        )


def thresholds(data):
    for limit in (0, 0.1, 0.2, 0.25, 0.35, 0.5, 0.75, 1, 1.5, 2):
        for tie in (False, True):
            pool = [
                r
                for r in data
                if r["max_loss"] <= limit and (not tie or r["same_bits"])
            ]
            best = min(pool, key=lambda r: (r["byte_group_MB"], -r["AP"]))
            yield dict(
                tolerance=limit,
                same_only=int(tie),
                options=len(pool),
                **{
                    k: best[k]
                    for k in (
                        "yolo_bits",
                        "pose_bits",
                        "AP",
                        "delta",
                        *d.STANDARD,
                        "max_loss",
                        "byte_group_MB",
                        "byte_group_saving_pct",
                        "extended_groups",
                        "pose_clipped",
                    )
                },
            )


def components():
    for y in p.conditions("uniform"):
        yield dict(network="YOLO", bits=int(y[-1]), unit="image", **cost(y))
    for m in BITS:
        k = key(7, m)
        yield dict(network="MambaPose", bits=m, unit="crop", **cost(k))


def grids(profile="w4x"):
    data = [decision(y, m, profile) for y in BITS for m in BITS]
    name = "selection" if profile == "w4x" else "literal"
    write(name, data)
    if profile == "w4x":
        for f in ("AP", "AP50", "AP75", "arms", "byte_group_MB"):
            write(f.lower() + "_matrix", table_grid(data, f))
        write("change_yolo", fixed("yolo"))
        write("change_mamba", fixed("mamba"))
        write("one_at_a_time", paths())
        write("interaction", (d.allocation(y, m) for y in BITS for m in BITS))
        write("thresholds", thresholds(data))
        write("units", components())
        write(
            "paired",
            [
                (d.paired(key(y, m), key(y, m + 1), "MambaPose adjacent"))
                for y in BITS
                for m in BITS[1:]
            ]
            + [
                d.paired(key(y, m), key(y + 1, m), "YOLO adjacent")
                for m in BITS
                for y in BITS[1:]
            ]
            + [
                d.paired(key(b, b), key(b + 1, b + 1), "Both adjacent")
                for b in BITS[1:]
            ]
            + [d.paired(key(y, m), key(7, 7), "Both A7") for y in BITS for m in BITS],
        )
        for i, tag in enumerate(("joints", "sports", "oks")):
            write(tag, (v for k in matrix() for v in d.details(k)[i]))
    else:
        write("literal_ap_matrix", table_grid(data, "AP"))
        write(
            "step_check",
            (d.check_match(key(y, m), key(y, m, "w4s")) for y in BITS for m in BITS),
        )


def hardware():
    for profile in ["grouped", "w8s", "w4s", "w2s", "w4n", "w4b", "w4x", "compact"]:
        for m in BITS:
            k = key(7, m, profile)
            metrics = points(k)
            rec = d.proof(k)
            (site,) = [
                r
                for r in rec["sites"]
                if r["kind"] == "feature" and r["site"] == w.SITE
            ]
            clips = sum(
                r["clipped"] for r in rec["sites"] if r["site"] in w.groups.stream(4)
            )
            yield dict(
                **d.expand(k),
                profile=profile,
                group=site["group"],
                steps="extended" if profile in ("w4x", "compact") else "literal",
                **{f: metrics[f] for f in (*a.AP, "arms", "wrists", "boxes")},
                **diff(k, key(7, m, "w4s")),
                **diff(k, key(7, m, "w4x"), "extended_"),
                wide_stream=int(profile not in ("w4b", "w4n")),
                stream_group=16 if profile == "w4b" else 2,
                stream_clips=clips,
                norm_zero_pct=100 * site["to_zero"] / site["nonzero"],
                **cost(k),
                scan_clips=sum(v[0] for v in rec["scans"]),
            )


def sources():
    write("detectors", d.detector_rows())
    write("detector_intervals", d.detector_intervals())
    write(
        "detector_audit",
        (
            d.detection_audit(y)
            for scope in ("uniform", "input")
            for y in p.conditions(scope)
        ),
    )


def audit():
    cases = [q for profile in d.GRIDS for q in matrix(profile)] + w.pairs("widthhw")
    assert len(set(cases)) == len(cases) == 120
    write("pose_audit", (d.audit(k) for k in cases))
    write("hardware", hardware())
    write("grids", (d.rows(k, profile) for profile in d.GRIDS for k in matrix(profile)))
    for k in w.pairs("widthhw"):
        assert d.proof(k)["design"]["boxes"] == d.proof(key(7, 7))["design"]["boxes"]
    print(
        "Full grid and controls",
        len(cases),
        "new crops",
        sum(points(k)["boxes"] for stage in w.STAGES for k in w.pairs(stage)),
    )


def diagnostics():
    ref = key(7, 7, "slite")
    for tag in ("w4x", "w4s", "w4n", "w4b", "sback", "sscan", "splain", "w2s", "stwo"):
        k = key(7, 7, tag)
        r = points(k)
        witness = d.proof(k)
        wide = [item for item in witness["sites"] if item["step_bits"] == 32]
        yield dict(
            **d.expand(k),
            profile=tag,
            **{f: r[f] for f in (*a.AP, "arms", "wrists", "boxes")},
            **diff(k, ref),
            same_integers=int(witness["raw"] == d.proof(ref)["raw"]),
            group=next(s["group"] for s in witness["sites"] if s["site"] == w.SITE),
            **{
                zone + "_wide": sum(item["region"] == zone for item in wide)
                for zone in ("backbone", "ss2d", "transformer")
            },
            scan_clips=sum(v[0] for v in witness["scans"]),
            **cost(k),
        )


def simple():
    static = d.static
    cases = static.pairs(static.STAGE)
    assert len(cases) == 24
    write("static_audit", (d.audit(k) for k in cases))
    data = [decision(y, m, "slite") for y in BITS for m in BITS]
    write("simple", data)
    for f in a.AP:
        write("simple_" + f.lower() + "_matrix", table_grid(data, f))
    write("simple_thresholds", thresholds(data))
    write("wide_steps", diagnostics())
    write(
        "simple_check",
        (d.check_match(key(y, m), key(y, m, "slite")) for y in BITS for m in BITS),
    )
    print(
        "Additional new trials",
        len(cases),
        "crops",
        sum(points(k)["boxes"] for k in cases),
    )
    for k in matrix("slite"):
        d.details(k)
    write("simple_oks", (v for k in matrix("slite") for v in d.details(k)[2]))
    write("simple_joints", (v for k in matrix("slite") for v in d.details(k)[0]))
    write("simple_sports", (v for k in matrix("slite") for v in d.details(k)[1]))

    # One fixed per-layer recipe for each model, including the scale type.
    def recipe():
        for name, k in (("YOLO", "uniform7"), ("MambaPose", key(7, 7, "slite"))):
            raw = p.read(a.target(k)) if name == "YOLO" else d.proof(k)
            n = 5000 if name == "YOLO" else raw["n"]
            for s in raw["sites"]:
                reuse = s["site"].endswith(" [stored]")
                g = s["group"]
                yield dict(
                    network=name,
                    **{
                        f: s[f]
                        for f in (
                            "region",
                            "kind",
                            "site",
                            "bits",
                            "group",
                            "step_bits",
                        )
                    },
                    reuse=int(reuse),
                    per_unit=s["values"] / n,
                    codes_B_per_group=(g * 7 + 7) // 8,
                    step_B_per_group=s["step_bits"] // 8,
                    encoded_B_per_unit=0.0
                    if reuse
                    else s["values"] / n / g * ((g * 7 + 7) // 8 + s["step_bits"] // 8),
                )

    write("layout_a7", recipe())


def packing():
    r = p.read(p.WORK / "widths/packing.json")
    assert len(r["images"]) == 28 and len(r["crops"]) == 73
    assert r["design"]["code"] == p.sha(p.CODE / "width_pack.py")
    assert r["design"]["weights"] == p.QMS
    assert r["design"]["inputs"] == p.sha(p.IMAGES) and r["design"]["probe"] == p.sha(
        p.CODE / "probe.py"
    )
    assert r["design"]["yolo"] == p.sha(a.target("uniform7"))
    assert all(
        v == p.sha(a.dest("uniform7", k)) for k, v in r["design"]["pose"].items()
    )
    for row in r["checks"]:
        if row["network"] != "YOLO":
            c = cost(("uniform7", row["network"]))
            assert (row["step_bytes"] + row["code_bytes"]) / row["units"] == c[
                "aligned_bytes"
            ]
    write("packing", r["checks"])
    p.write(OUT / "packing.json", r, mutable=True)


if __name__ == "__main__":
    assert p.sources() == p.read(p.WORK / "sources.json")
    for part in sys.argv[1:] or [
        "yolo",
        "main",
        "literal",
        "audit",
        "simple",
        "packing",
    ]:
        if part == "yolo":
            sources()
        elif part == "main":
            grids()
        elif part == "literal":
            grids("w4s")
        elif part == "audit":
            audit()
        elif part == "simple":
            simple()
        elif part == "packing":
            packing()
        else:
            raise ValueError(part)
