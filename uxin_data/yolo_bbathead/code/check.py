"""Offline verification of the delivered data and chart sources, standard library only."""

import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median

DEST = Path(__file__).resolve().parents[1]
AUDIT = DEST / "audit"
AP = ("person_AP", "ball_AP", "bat_AP")
FAMILIES = {"N", "C", "LSQ", "W", "H"}


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:
        raise RuntimeError("Assertions required")
    ev = json.loads((AUDIT / "evidence.json").read_bytes())
    brief = rows(DEST / "results.csv")
    full = rows(AUDIT / "comparison.csv")
    refs = {r["run"]: r for r in ev["records"]}
    methods = {r["run"]: r for r in full}
    assert (
        len(brief) == 21
        and len(full) == len(refs) == len(methods) == 27
        and refs.keys() == methods.keys()
    )
    assert len({r["unchanged_sha256"] for r in refs.values()}) == 1
    assert {r["variant"] for r in full if r["bits"] == "3"} == {
        "Exact",
        "Paper",
        "Filter",
        "Group",
        "Aware",
        "Tri+",
    }
    assert (
        ev["stage"] == 4
        and ev["original_weight"] == 0.65
        and ev["worst_weight"] == 0.35
        and set(ev["frozen_hashes"]) == {"vp6", "nh5", "vp7"}
        and ev["data"]["mlb"] == 256
        and ev["data"]["person_annotations"] == 827
        and ev["data"]["person"] == 384
        and ev["data"]["bbat"] == 600
    )
    for name, p in refs.items():
        row = methods[name]
        b = int(row["bits"])
        assert (p["method"], p["bits"], p["variant"]) == (
            row["method"],
            b,
            row["variant"],
        )
        assert p["key"] == "vp6_nh5_vp7_" + name
        assert all(p["bank_hashes"][k] == sig for k, sig in ev["frozen_hashes"].items())
        assert set(p["bank_hashes"]) == set(p["key"].split("_"))
        assert int(row["qms_bytes"]) == p["qms_bytes"]
        assert 8 * int(row["head_weight_bytes"]) == 2241920 * b
        assert sum(p["histogram"].values()) == 2241920
        if b == 3:
            assert set(p["histogram"]) == {"-1", "0", "1"}
        if p["method"] == "C":
            assert name == f"vp{b}"
        if p["method"] == "H":
            assert name == ("bh5" if b == 5 else "vh" + str(b))
        assert math.isclose(float(row["qms_mib"]), p["qms_bytes"] / 1048576)
        for k, den in (
            ("saved_vs_full_w8_pct", "reference_qms_bytes"),
            ("saved_vs_head_w8_pct", "control_qms_bytes"),
        ):
            assert math.isclose(
                float(row[k]), 100 * (1 - p["qms_bytes"] / ev[den]), abs_tol=1e-11
            )
        assert math.isclose(
            float(row["zero_pct"]), 100 * p["histogram"].get("0", 0) / 2241920
        )
        loss = 0.0
        for v, weight, prefix in (("dev", 0.65, ""), ("mirror", 0.35, "mirror_")):
            metrics = p[v]["metrics"]
            outputs = p[v]["outputs"]
            assert outputs["detect"] == ev["control_outputs"][v]["detect"]
            if name == "w8":
                assert outputs == ev["control_outputs"][v]
                assert p["qms_sha256"] == ev["control_qms_sha256"]
                assert p["qms_bytes"] == ev["control_qms_bytes"]
            assert p[v]["integer_ops"] > 0 and len(metrics) == 8
            assert set(p[v]["types"]) <= {
                "torch.bool",
                "torch.int8",
                "torch.int16",
                "torch.int32",
                "torch.int64",
                "torch.uint8",
            }
            assert metrics["person_AP"] == refs["w8"][v]["metrics"]["person_AP"]
            assert all(
                float(row[prefix + k]) == x and 0 <= x <= 100
                for k, x in metrics.items()
            )
            # Reconstruct all three F1s and the visible-endpoint rate from the counts.
            details = p[v]["details"]
            for tag, gt in (("ball", 362), ("bat", 489), ("mlb", 256)):
                counts = details[tag]
                assert counts["gt"] == gt and 0 <= counts["tp"] <= min(
                    gt, counts["pred"]
                )
                assert math.isclose(
                    metrics[tag + "_F1"],
                    200 * counts["tp"] / (gt + counts["pred"]),
                    abs_tol=1e-10,
                )
            assert details["points"]["visible"] == 964
            assert math.isclose(
                metrics["endpoints"], 100 * details["points"]["point10"] / 964
            )
            keys = (
                "ball_AP",
                "bat_AP",
                "ball_F1",
                "bat_F1",
                "endpoints",
                "mlb_AP",
                "mlb_F1",
            )
            declines = [max(0, ev["all_w8"][v][k] - metrics[k]) for k in keys]
            current = sum(declines) / 7 + 0.35 * max(declines)
            assert math.isclose(float(row[v + "_loss"]), current, abs_tol=1e-10)
            loss += weight * current
        assert math.isclose(float(row["selection_loss"]), loss, abs_tol=1e-10)
        for k in AP:
            assert math.isclose(
                float(row["weighted_" + k]),
                0.65 * float(row[k]) + 0.35 * float(row["mirror_" + k]),
                abs_tol=1e-10,
            )
            assert math.isclose(
                float(row["delta_" + k]),
                float(row[k]) - float(methods["w8"][k]),
                abs_tol=1e-10,
            )
    tri = min(
        (r for r in full if r["bits"] == "3"),
        key=lambda r: (
            float(r["selection_loss"]),
            refs[r["run"]]["model_bytes"],
            r["run"],
        ),
    )
    assert tri["variant"] == ev["ternary_winner"] == brief[-1]["variant"]
    assert {r["run"] for r in brief} == {
        r["run"] for r in full if 4 <= int(r["bits"]) <= 7
    } | {tri["run"]}
    assert all(r.items() <= methods[r["run"]].items() for r in brief)
    layers = rows(AUDIT / "layers.csv")
    assert len(layers) == 33 * 27
    for name in methods:
        subset = [r for r in layers if r["run"] == name]
        assert (
            len({r["layer"] for r in subset}) == 33
            and sum(int(r["weights"]) for r in subset) == 2241920
        )
        assert {r["branch"] for r in subset} == {"class", "box", "keypoints"}
        for base in ev["head"]:
            branch = [r for r in subset if r["branch"] == base["branch"]]
            n = sum(int(r["weights"]) for r in branch)
            assert len(branch) == base["matrices"] and n == base["weights"]
            assert math.isclose(
                100 * sum(int(r["small"]) for r in branch) / n, base["below_eighth_pct"]
            )
        assert math.isclose(
            100 * median(float(r["relative_rmse"]) for r in subset),
            float(methods[name]["median_layer_rmse_pct"]),
        )
        assert sum(int(r["erased_channels"]) for r in subset) == int(
            methods[name]["erased_channels"]
        )
    back = rows(DEST / "backbone.csv")
    for table, families in [(brief, FAMILIES), (back, FAMILIES - {"H"})]:
        assert len(table) == 4 * len(families) + 1
        assert {(r["method"], int(r["bits"])) for r in table} == (
            {(m, b) for m in families for b in range(4, 8)} | {("三元權重", 3)}
        )
    assert (
        hashlib.sha256((DEST / "backbone.csv").read_bytes()).hexdigest()
        == ev["backbone_csv_sha256"]
    )
    data_sha = hashlib.sha256((DEST / "results.csv").read_bytes()).hexdigest()
    assert data_sha == ev["results_csv_sha256"]
    for k in AP:
        stem = DEST / "figures" / k.lower()
        source = f"{k} {data_sha}"
        buf = stem.with_suffix(".png").read_bytes()
        assert (
            buf.startswith(bytes.fromhex("89504e470d0a1a0a")) and source.encode() in buf
        )
        svg = ET.parse(stem.with_suffix(".svg"))
        assert svg.findtext(".//{*}description") == source
        assert svg.find(".//{*}path") is not None and svg.find(".//{*}image") is None
    for filename in ("bbathead_ap.pdf", "tables.pdf"):
        assert (DEST / filename).read_bytes().startswith(b"%PDF")
    print(
        "Checked 27 pairs of views, 891 layer records, 21 plotted settings, 17 Backbone references and 3 chart sources."
    )
    print("Selected ternary", tri["variant"])


if __name__ == "__main__":
    verify()
