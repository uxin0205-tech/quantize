"""Paired effects, raw operating points and controlled diagnostics for the 06 study."""

import csv

import numpy as np

from .protocol import ROOT, RUN, read, sha
from .system_eval import BASE, HERE
from .system_stats import DRAWS, SEED
from .thesis_replay import BOX, DETECTORS, OUT, PAIRS, check, paired, validated


def table(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def points(src, folder, prior=False):
    values = {}
    for name, entry in src.items():
        path = folder / entry["file"]
        check(sha(path) == entry["sha"], path)
        draws = np.load(path, allow_pickle=False)
        if prior:
            draws = draws[:, 0]
        check(draws.shape == (DRAWS,) and np.isfinite(draws).all(), name)
        values[name] = np.r_[entry["AP"], draws]
    return values


def ci(x, field="delta"):
    lo, hi = np.quantile(x[1:], [0.025, 0.975])
    return {field: x[0], field + "_lo": lo, field + "_hi": hi}


def person(data, new, old):
    rows = []
    for label in DETECTORS:
        rec = read(BOX / label / (BASE + "-scores.json"))["result"]
        pose = label + "-w6467"
        check(new[label][0] == rec["AP"], label)
        r = dict(
            s16=label,
            qms_bytes=data["y"].get(label, {}).get("bytes", ""),
            **{
                k: rec[k]
                for k in (
                    "boxes",
                    "AP",
                    "AP50",
                    "AP75",
                    "AP_S",
                    "AP_M",
                    "AP_L",
                    "F1",
                    "TP",
                    "FP",
                    "FN",
                )
            },
            **ci(new[label] - new["reference"], "person_vs_reference"),
            **ci(new[label] - new["compact"], "person_vs_compact"),
            pose_w6467=old[pose][0],
            **ci(old[pose] - old["compact-w6467"], "pose_vs_compact"),
        )
        rows.append(r)
    table("person", rows)


def motion(data):
    folder = HERE / "crops/compact"
    proof = read(folder / "proof.json")
    check(proof["geometry"] == sha(folder / "geometry.npz"), "Changed geometry")
    with np.load(folder / "geometry.npz") as f:
        geometry = dict(f)
    rows = []
    for name, v in data["runs"].items():
        if v["y"] != "compact":
            continue
        pred, ref, p, _r = paired(v["m"], "w8")
        check(
            p["inputs"] == sha(folder / "proof.json")
            and p["scores"]["AP"] == v["AP"]
            and p["qms"] == data["m"][v["m"]]["hash"],
            name,
        )
        for key in ("ids", "score", "area", "bbox"):
            np.testing.assert_array_equal(pred[key], geometry[key])
        # Invert the affine scale for distances. The shared center cancels.
        shift = (pred["kp"][..., :2].astype(float) - ref["kp"][..., :2]) * (
            (192, 256) / geometry["scale"][:, None, :]
        )
        dist = np.linalg.norm(shift, axis=-1)
        change = pred["selected"] != ref["selected"]
        rows.append(
            {
                "m04": v["m"],
                "key": data["m"][v["m"]]["key"],
                "qms_bytes": p["bytes"],
                "AP": v["AP"],
                "F1": v["F1"],
                "wrists_PCK": v["wrists"],
                "arms_PCK": v["arms"],
                "joints": change.size,
                "different_cells": int(change.sum()),
                "cell_disagreement_pct": 100 * change.mean(),
                "median_px": np.median(dist),
                "p90_px": np.quantile(dist, 0.9),
                "same_cell_median_px": np.median(dist[~change]),
                "other_cell_median_px": np.median(dist[change]) if change.any() else "",
                "score_mae": np.abs(
                    pred["kp"][..., 2].astype(float) - ref["kp"][..., 2]
                ).mean(),
            }
        )
    table("m04", rows)


def swaps(new, old):
    rows = []
    for tag, (a, b) in PAIRS.items():
        aa, bb = old["compact-" + a], old["compact-" + b]
        ba, ab = new[f"xy-{b}_score-{a}"], new[f"xy-{a}_score-{b}"]
        xy = ((ba - aa) + (bb - ab)) / 2
        conf = ((ab - aa) + (bb - ba)) / 2
        np.testing.assert_allclose(xy + conf, bb - aa, atol=1e-11)
        rows.append(
            dict(
                comparison=tag,
                A=a,
                B=b,
                original=aa[0],
                only_xy=ba[0],
                only_conf=ab[0],
                both=bb[0],
                **ci(bb - aa, "total"),
                **ci(ba - aa, "xy_first"),
                **ci(ab - aa, "conf_first"),
                **ci(xy, "average_xy"),
                **ci(conf, "average_conf"),
                **ci(bb - ba - ab + aa, "interaction"),
            )
        )
    table("swap", rows)


def contrasts(data, new, old):
    rows = []
    for tag, a, b in [
        ("Y_T4_W4", "compact-w6467", "ynw4-w6467"),
        ("Y_T4_LSQ4", "compact-w6467", "ynlsq4-w6467"),
        ("Y_T4_SD4", "compact-w6467", "ynsd4-w6467"),
        ("Y_T4_F4", "compact-w6467", "ynf4-w6467"),
        ("Y_equal", "yequal-w6467", "compact-w6467"),
        ("Y_gate", "ygate-w6467", "compact-w6467"),
        ("M_T4_W4", "compact-table4", "compact-uniform4"),
        ("M_T4_LSQ4", "compact-table4", "compact-lsq4"),
        ("M_T4_SD4", "compact-table4", "compact-msd4"),
        ("M_T4_F4", "compact-table4", "compact-feature4"),
        ("M_SS2D_time", "compact-bit-combined", "compact-table4"),
        ("M_SS2D_SD4", "compact-mscan", "compact-table4"),
        ("M_QAT3", "compact-vector", "compact-parent"),
        ("M_QAT4", "compact-mvector", "compact-mstart"),
        ("S_balance_ref", "balanced-w6467", "reference"),
        ("S_balance_8", "balanced-w6467", "w8-w8"),
        ("S_low_ref", "ygate-mvector", "reference"),
        ("S_compact_8", "compact-w6467", "w8-w8"),
    ]:
        x, y = (data["runs"][k] for k in (a, b))
        if tag.startswith("M_"):
            check(x["y"] == y["y"] == "compact", tag)
        if tag.startswith("Y_"):
            check(x["m"] == y["m"] == "w6467", tag)
        delta = ci(new[x["y"]] - new[y["y"]], "person") if tag.startswith("Y_") else {}
        rows.append(
            dict(
                comparison=tag,
                first=a,
                second=b,
                **ci(old[a] - old[b], "pose"),
                qms_bytes_delta=x["bytes"] - y["bytes"] if y["bytes"] else "",
                **delta,
            )
        )
    table("effects", rows)
    rows = []
    for ya, yb, ma, mb in [
        ("w8", "compact", "w8", "w6467"),
        ("compact", "yfour", "w6467", "mchoice"),
        ("compact", "ygate", "mstart", "mvector"),
        ("compact", "ygate", "mstart", "mspatial"),
    ]:
        aa, ab, ba, bb = [old[f"{y}-{m}"] for y in (ya, yb) for m in (ma, mb)]
        rows.append(
            dict(
                y0=ya,
                y1=yb,
                m0=ma,
                m1=mb,
                AP00=aa[0],
                AP01=ab[0],
                AP10=ba[0],
                AP11=bb[0],
                **ci(ba - aa, "change_y"),
                **ci(ab - aa, "change_m"),
                **ci(bb - aa, "combined"),
                **ci(bb - ba - ab + aa, "interaction"),
            )
        )
    table("interaction", rows)


def dev():
    rows = []
    plans = []
    for tag, methods, folder in [
        ("s16", ["j4", "h4", "n4", "t4", "f4", "l4"], RUN / "s16/dev"),
        ("m04", ["j4", "h4", "n4", "t4", "b4"], ROOT / "runs/m04/adaptive/dev"),
    ]:
        sample = None
        calibration = None
        for m in methods:
            key = f"p6_{m}_t6_p6" if tag == "s16" else f"{m}_{m}_{m}_w8"
            path = folder / (key + ".json")
            spec = ROOT / "runs" / tag / "adaptive/bank" / m / "spec.json"
            source = read(spec)
            r = read(path)
            rec = source["recipe"]
            base = read(HERE / "sources.json")["base"]["inputs"][tag]["w8_sha256"]
            pool = rec["images"] if tag == "s16" else rec["data"]
            if sample is None:
                sample = r["data"]
                calibration = pool
            check(
                r["data"] == sample
                and calibration == pool
                and source["base_sha256"] == base
                and rec["seed"] == 1220
                and source["sha256"]
                == r["bank_hashes"][m]
                == sha(spec.with_name("ints.npz")),
                key,
            )
            grid = m in ("j4", "h4", "n4", "t4")
            codebook, feedback = m in ("n4", "t4"), m in ("h4", "t4")
            if grid:
                if tag == "m04":
                    check(
                        (rec["nonuniform"], rec["cross_groups"], rec["moments"])
                        == (codebook, feedback, "flat"),
                        key,
                    )
                elif feedback:
                    check(
                        rec["parent"] == ("n4" if codebook else "j4")
                        and rec["localized"] == 0.5
                        and rec["full_feedback"] == 2,
                        key,
                    )
                else:
                    check(
                        rec["moments"] == "mixed"
                        and rec["scale"] == ("table" if codebook else "joint"),
                        key,
                    )
            if grid or (tag, m) in (("s16", "l4"), ("m04", "b4")):
                plans.append(
                    {
                        "stage": "Y" if tag == "s16" else "M",
                        "method": m,
                        "role": "factorial" if grid else "additional_control",
                        "s16": f"p6_{m}_t6_z1fp" if tag == "s16" else "p6_t4_t6_z1fp",
                        "m04": "f6_f4_f6_c7" if tag == "s16" else key,
                        "status": ("existing" if m == "t4" else "proposed"),
                        "B1_id": ("compact-w6467" if tag == "s16" else "compact-table4")
                        if m == "t4"
                        else "",
                        "weight_source": str(
                            spec.with_name("ints.npz").relative_to(ROOT)
                        ),
                        "sha256": source["sha256"],
                    }
                )
            met = r["metrics"]
            rows.append(
                {
                    "model": tag,
                    "method": m,
                    "config": key,
                    "AP": met.get("AP", ""),
                    "person_AP": met.get("person_AP", ""),
                    "ball_AP": met.get("ball_AP", ""),
                    "bat_AP": met.get("bat_AP", ""),
                    "mlb_F1": met.get("mlb_F1", ""),
                    "loss": r["loss"],
                    "nonuniform": codebook if grid else "",
                    "cross_groups": feedback if grid else "",
                    "seed": rec["seed"],
                    "scores": str(path.relative_to(ROOT)),
                    "recipe": str(spec.relative_to(ROOT)),
                }
            )
    table("development", rows)
    table("design", plans)


def main():
    data = validated()
    info = read(OUT / "evidence.json")
    check(
        info["draws"] == DRAWS
        and info["seed"] == SEED
        and info["source"] == sha(HERE / "sources.json"),
        "Invalid draws",
    )
    old = points(info["prior"], HERE / "resampling", True)
    new = points(info["new"], OUT / "draws")
    person(data, new, old)
    motion(data)
    swaps(new, old)
    contrasts(data, new, old)
    dev()


if __name__ == "__main__":
    main()
