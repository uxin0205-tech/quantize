"""Collect verified integer outputs. Full fits and the exploratory 6-bit controls stay separate."""

import csv
import json
import sys

import numpy as np
from setup_study import (
    BBAT,
    BINS,
    BRANCHES,
    CASES,
    DEST,
    ENGINE,
    ORIGIN,
    OUT,
    PAIRS,
    PARENTS,
    ROOT,
    SEED,
    VIEWS,
    N,
    check_anchors,
    key,
    read,
    result,
    sha,
)

# isort: split
from head_plan import FROZEN, WIDTH, reference, result_path
from stepwise.design import ALPHA, COLUMNS, decision

METRICS = ("ball_AP", "bat_AP", "ball_F1", "bat_F1", "endpoints")
AUDIT = DEST / "audit"
BASE = "vh6"
LABELS = {}
for fit, (method, bits, parent) in PAIRS.items():
    LABELS[parent] = (method, bits, "base", parent)
    LABELS[fit] = (method, bits, "Z1FP", parent)
for model, (fit, branch) in BRANCHES.items():
    method, bits, parent = PAIRS[fit]
    LABELS[model] = (method, bits, branch, parent)


def title(m):
    method, bits, kind, _ = LABELS[m]
    return f"{method}{bits}" + ("" if kind == "base" else " + " + kind)


def csv_out(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draws(m, view):
    row = read(result(m, view))
    with np.load(OUT / "resample" / f"{m}-{view}.npz", allow_pickle=False) as a:
        assert int(a["seed"]) == 1229 and int(a["groups"]) == 232
        assert (
            str(a["record"]) == sha(result(m, view))
            and str(a["order"]) == row["data"]["bbat_ids"]
        )
        assert a["draws"].shape == (2000, len(METRICS))
        np.testing.assert_allclose(
            a["point"], [row["metrics"][c] for c in METRICS], atol=1e-7, rtol=0
        )
        return a["draws"]


def intervals(rows, views):
    contrasts = []
    for view in views:
        values = {m: draws(m, view) for m in rows}
        for m in rows:
            for ref in dict.fromkeys((LABELS[m][3], BASE)):
                if m == ref:
                    continue
                low, high = np.percentile(values[m] - values[ref], (2.5, 97.5), axis=0)
                for i, field in enumerate(METRICS):
                    change = (
                        rows[m][view]["metrics"][field]
                        - rows[ref][view]["metrics"][field]
                    )
                    contrasts.append(
                        dict(
                            view=view,
                            run=m,
                            ref=ref,
                            model=title(m),
                            comparison=title(ref),
                            metric=field,
                            delta=change,
                            lower95=low[i],
                            upper95=high[i],
                            groups=232,
                            draws=2000,
                        )
                    )
    return contrasts


def audit(m, view, cap):
    path = result(m, view)
    row = read(path)
    anchor = read(reference(view))
    assert row["key"] == key(m) == cap["key"] and row["view"] == view
    assert row["policy"] == dict(
        zip(("backbone", "neck", "detect", "pose"), (*FROZEN, m), strict=True)
    )
    assert row["data"] == anchor["data"] and row["images"] == {
        "detect": 384,
        "pose": 856,
    }
    assert cap["bank_hashes"] == row["bank_hashes"]
    assert all(row["bank_hashes"][p] == anchor["bank_hashes"][p] for p in FROZEN)
    assert (
        row["one_class"] == cap["one_class"]
        and cap["one_class"]["removed_parameters"] == 60909
    )
    assert row["outputs"]["detect"] == anchor["outputs"]["detect"]
    assert row["metrics"]["person_AP"] == anchor["metrics"]["person_AP"]
    assert sha(OUT / "predictions" / (path.stem + ".bin")) == row["outputs"]["pose"]
    assert row["integer_ops"] > 0 and set(row["types"]) <= {
        "torch." + x for x in ("bool", "int8", "uint8", "int16", "int32", "int64")
    }
    assert set(row["metrics"]) == set(COLUMNS) and all(
        0 <= val <= 100 for val in row["metrics"].values()
    )
    assert (
        row["ball"]["gt"] == 362
        and row["bat"]["gt"] == 489
        and row["points"]["visible"] == 964
    )
    assert row["bat"]["groups"] == 232 and row["mlb"]["gt"] == 256
    if m in PARENTS:
        old = read(result_path(m, view))
        assert all(
            old[k] == row[k]
            for k in ("outputs", "metrics", "data", "one_class", "bank_hashes")
        )
    return {
        k: row[k]
        for k in (
            "metrics",
            "ball",
            "bat",
            "points",
            "mlb",
            "outputs",
            "integer_ops",
            "types",
        )
    } | {"sha256": sha(path)}


def collect(m, views):
    model, bits, kind, parent = LABELS[m]
    cap = read(OUT / "capacity" / (m + ".json"))
    qms = OUT / "models" / (m + ".qms")
    assert qms.stat().st_size == cap["qms_bytes"] and sha(qms) == cap["qms_sha256"]
    assert cap["head_bytes"] * 8 == WIDTH * bits
    item = {
        k: cap[k]
        for k in (
            "key",
            "qms_bytes",
            "qms_sha256",
            "head_bytes",
            "unchanged_sha256",
            "bank_hashes",
            "one_class",
        )
    }
    item["model_file"] = str(qms.relative_to(ROOT))
    diag = {}
    if kind != "base":
        spec = read(OUT / "bank" / m / "spec.json")
        assert (
            spec["sha256"]
            == cap["bank_hashes"][m]
            == sha(OUT / "bank" / m / "ints.npz")
        )
        assert spec["bits"] == bits and spec["regions"] == ["pose"]
        item["recipe"] = r = spec["recipe"]
        if kind == "Z1FP":
            assert (
                r["option"],
                r["fraction"],
                r["n"],
                r["seed"],
                r["parent"],
                r["teacher"],
            ) == ("f", 0.70, N, SEED, parent, "w8")
            assert r["student"] == key(parent) and r["rom"] == sha(
                BINS / "s16-int16.bin"
            )
            assert r["images"] == read(OUT / "splits.json")["image_digest"]
            assert r["solver"] == sha(ENGINE / "adaptive/restore.py")
        else:
            assert r["from_fit"] == BRANCHES[m][0] and r["branch"] == kind
        diag = read(OUT / "deltas" / (m + ".json"))
        assert len(diag) == (9 if kind == "Z1FP" else 3)
    for v in views:
        item[v] = audit(m, v, cap)
    item["diagnostics"] = diag
    return item


def summary(m, item, views):
    method, bits, kind, parent = LABELS[m]
    data = dict(
        run=m, model=title(m), method=method, bits=bits, calibration=kind, parent=parent
    )
    for v in views:
        r = item[v]
        fields = {
            k: r["metrics"][k]
            for k in (
                "person_AP",
                "ball_AP",
                "bat_AP",
                "ball_F1",
                "bat_F1",
                "endpoints",
                "mlb_AP",
                "mlb_F1",
            )
        }
        fields.update(
            ball_misses=r["ball"]["miss"],
            ball_false_positives=r["ball"]["false_positive"],
            bat_misses=r["bat"]["gt"] - r["bat"]["tp"],
            bat_false_positives=r["bat"]["pred"] - r["bat"]["tp"],
        )
        ref = read(ORIGIN / v / "w8_w8_w8_w8.json")["metrics"]
        fields["view_loss"] = decision(r["metrics"], 3, ref)
        data.update(
            {("" if v == "dev" else "mirror_") + k: w for k, w in fields.items()}
        )
    if "mirror" in views:
        data["selection_loss"] = (
            ALPHA * data["view_loss"] + (1 - ALPHA) * data["mirror_view_loss"]
        )
        if kind == "base":
            with (BBAT / "results.csv").open(encoding="utf-8-sig") as f:
                prev = next(row for row in csv.DictReader(f) if row["run"] == m)
            assert abs(float(prev["selection_loss"]) - data["selection_loss"]) < 1e-10
    diag = item["diagnostics"]
    data.update(
        qms_bytes=item["qms_bytes"],
        qms_mib=item["qms_bytes"] / 2**20,
        head_weight_B=item["head_bytes"],
        changed_codes=sum(r["changed"] for r in diag.values()),
        changed_scales=sum(r["changed_steps"] for r in diag.values()),
    )
    return data


def check_branch_predictions(views):
    # A box-only update cannot change logits or which grid cells are chosen.
    # Endpoint coordinates do not enter the class and box NMS procedure.
    for name, (fit, branch) in BRANCHES.items():
        for v in views:
            ref = fit if branch == "cls" else PAIRS[fit][2]

            def load_array(k, v=v):
                return np.memmap(
                    OUT / "predictions" / f"{k}-{v}.bin",
                    mode="r",
                    dtype="<i2",
                    shape=(856, 300, 12),
                )

            a, b = load_array(name), load_array(ref)
            assert np.array_equal(a[:, :, 4:6], b[:, :, 4:6])
            if branch == "box":
                assert np.array_equal(a[:, :, 6:], b[:, :, 6:])


def process(phase):
    views = ("dev",) if phase == "preview" else VIEWS
    full = phase == "final"
    cases = CASES + list(BRANCHES) if full else CASES
    check_anchors()
    records = {m: collect(m, views) for m in cases}
    assert len({r["unchanged_sha256"] for r in records.values()}) == 1
    if full:
        check_branch_predictions(views)
    rows = {m: summary(m, r, views) for m, r in records.items()}
    ordered = sorted(
        CASES, key=lambda m: (-rows[m]["bits"], rows[m]["method"], m not in PARENTS)
    )
    for m in ordered:
        d = rows[m]
        print(
            f"{title(m):12s}",
            *(
                f"{d[k]:.4f}"
                for k in ("ball_AP", "bat_AP", "ball_F1", "bat_F1", "endpoints")
            ),
            round(d.get("selection_loss", d["view_loss"]), 4),
            d["qms_bytes"],
        )
    if phase == "preview":
        csv_out(OUT / "preview/dev.csv", [rows[k] for k in ordered])
        return
    cis = intervals(records, views)
    csv_out(DEST / "results.csv", [rows[k] for k in ordered])
    if full:
        csv_out(AUDIT / "branches.csv", [rows[m] for m in BRANCHES])
    csv_out(AUDIT / "intervals.csv", cis)
    csv_out(
        AUDIT / "layers.csv",
        [
            dict(run=m, model=title(m), layer=name, **d)
            for m, r in records.items()
            for name, d in r["diagnostics"].items()
        ],
    )
    audit_data = {
        "frozen": ["C6", "H5", "C7"],
        "system": read(ENGINE / "runs/final06/system/sources.json")["base"]["commit"],
        "activation": "dynamic grouped A8",
        "rom": read(BINS / "layout.json")["s16"]["sha256"],
        "rom_format": "direct signed INT16",
        "splits": read(OUT / "splits.json"),
        "source": read(reference("dev"))["data"],
        "all_W8": {v: read(ORIGIN / v / "w8_w8_w8_w8.json")["metrics"] for v in VIEWS},
        "original_weight": ALPHA,
        "reference": BASE,
        "main": CASES,
        "posthoc": list(BRANCHES) if full else [],
        "records": records,
    }
    (AUDIT / "evidence.json").write_text(
        json.dumps(audit_data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    best = min(ordered, key=lambda m: rows[m]["selection_loss"])
    print("Lowest main loss", title(best), rows[best]["selection_loss"])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["preview"], ["main"], ["final"]):
        raise SystemExit("Choose preview, main or final")
    process(sys.argv[1])
