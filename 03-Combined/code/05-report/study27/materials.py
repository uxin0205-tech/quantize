"""Combine published stage-1 tables and verified stage-2 evidence for a single archive."""

import csv
import hashlib
import io
import json
from collections import Counter
from statistics import mean
from zipfile import ZipFile

import numpy as np

from final06.protocol import RUN, read, sha, write
from final06.system_eval import HERE

from . import figures as fig
from . import plan as y
from . import pose_plan as m
from .estimate import ROOT, SEEDS
from .share import DATA, SHARE, C, M, Y, save_table
from .uncertainty import export as export_draws

ARCHIVE = RUN / "thesis/review/audit/study.zip"
BASE = SHARE / C / "data"
Y_TAG = {
    **fig.Y_NAMES,
    "ynw4": "等距 W4",
    "ynlsq4": "原 LSQ4",
    "ynsd4": "SD4",
    "ynlssd4": "學習尺度 SD4",
    "ynf4": "F4",
    "compact": "精簡版 T4",
    "balanced": "平衡版",
    "w8": "YOLO W8",
}
M_TAG = {
    **fig.M_NAMES,
    "uniform4": "等距 W4",
    "lsq4": "原 LSQ4",
    "msd4": "SD4",
    "mlssd4": "學習尺度 SD4",
    "table4": "三區 T4",
    "feature4": "三區 F4",
    "mscan": "SS2D 改 SD4",
    "mscanls": "SS2D 改學習尺度 SD4",
    "mstart": "T4 / M4 / F4",
    "mvector": "原向量訓練",
    "w6467": "6/4/6/7",
    "w8": "MambaPose W8",
}
GROUPS = {"yolo": fig.Y_NAMES, "mamba": fig.M_NAMES}
SITES = {"yolo": Y, "mamba": M}
TABLES = {"yolo": "fusion-results", "mamba": "grid-results"}


def legacy():
    with ZipFile(ARCHIVE) as z:
        seen = set()
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, f = line.split("  ")
            if hashlib.sha256(z.read(f)).hexdigest() != digest or f in seen:
                raise ValueError("Invalid baseline archive")
            seen.add(f)
        if len(seen) != 100 or len(z.namelist()) != 101:
            raise ValueError("Wrong baseline snapshot")
        prefix = C + "/checks/"
        out = {}
        for key, count in (("AP", 124), ("QAT", 33), ("effects", 17)):
            raw = z.read(prefix + key + ".csv")
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            if len(rows) != count:
                raise ValueError("Unexpected stage one dataset")
            out[key] = rows
        out["checks"] = json.loads(z.read(prefix + "checks.json"))
        if out["checks"]["source"] != sha(HERE / "sources.json"):
            raise ValueError("Different system version")
    return out


def score_record(r):
    return {
        "id": r["code"],
        "images": 5000,
        "boxes": r["boxes"],
        "Pose_AP": r["AP"],
        "F1": r["F1"],
        "proof": r["scores_sha"],
        "matches": r["matches"],
    }


def linkages():
    audits = [read(y.YOLO / "audit.json"), read(m.POSE / "audit.json")]
    for group, audit in zip(("yolo", "mamba"), audits, strict=True):
        tag = "s16" if group == "yolo" else "m04"
        old = next(
            x for x in read(y.OUT / "rtl/binding-reference.json") if x["model"] == tag
        )
        candidates = read(y.OUT / "rtl" / ("binding-" + group + ".json"))
        fits = {f["tag"]: f for f in audit["fits"]}
        if len(candidates) != len(fits):
            raise ValueError("Missing ROM bindings")
        for x in candidates:
            f = fits[x["profile"]]
            if x["qms"] != f["qms"]:
                raise ValueError("The audited checkpoint has changed")
            yield {
                k: x[k]
                for k in (
                    "model",
                    "profile",
                    "qms",
                    "manifest",
                    "tables",
                    "sites",
                    "entries",
                    "bytes",
                    "same_rom",
                    "sha256",
                )
            } | {"same_sites": x["aliases"] == old["aliases"]}


def train_record(area, row, by_code, fit, tasks, method):
    yolo = area == "yolo"
    arm, s = row["arm"], row["seed"]
    code = row["code"]
    model = row["det" if yolo else "pose"]
    if model != fit["tag"] or fit["qms"] != row["det_sha" if yolo else "pose_sha"]:
        raise ValueError("Mismatch between scored and fitted weight streams")
    old = "ynlsq4-w6467" if yolo else "compact-" + m.BASELINE[arm[0]]
    job = ("neck" if yolo else "pose_fit") + f" fit {arm} {s}"
    target = f"stage pose {model}" if yolo else f"pose_fit pose {arm} {s}"
    if (
        tasks[job]["sha256"] != fit["fit" if yolo else "fit_sha"]
        or tasks[target]["sha256"] != row["scores_sha"]
    ):
        raise ValueError(("Training or score receipt mismatch", model))
    ref = by_code[old]["AP"]
    return {
        "model": "YOLO" if yolo else "MambaPose",
        "method": method,
        "arm": arm,
        "seed": s,
        "yolo_bits": "6/4/6/6",
        "mamba_bits": "6/4/6/7" if yolo else "4/4/4/8",
        "train_job": job,
        "train_status": tasks[job]["status"],
        "updates": fit["steps"],
        "update_unit": "融合區 42 個矩陣" if yolo else "前三區 53 個矩陣",
        "score_job": target,
        "score_status": tasks[target]["status"],
        "score_id": code,
        "images": 5000,
        "boxes": row["boxes"],
        "Pose_AP": row["AP"],
        "control_id": old,
        "control_AP": ref,
        "delta_AP": row["AP"] - ref,
        "training_record_sha256": tasks[job]["sha256"],
    }


def fit_mamba():
    audit = read(m.POSE / "audit.json")
    rows = []
    for x in audit["fits"]:
        fixed = {
            k: x[k]
            for k in (
                "tag",
                "arm",
                "seed",
                "steps",
                "fit",
                "check",
                "lr_weight",
                "lr_step",
                "qms",
                "bytes",
                "fit_sha",
                "confirmation_AP",
                "confirmation_sha",
            )
        }
        fixed["initial_nmse"] = x["epochs"][0]["vector_nmse"]
        fixed["final_nmse"] = x["epochs"][-1]["vector_nmse"]
        fixed["initial_cell_change"] = x["epochs"][0]["changed_cell_fraction"]
        fixed["final_cell_change"] = x["epochs"][-1]["changed_cell_fraction"]
        for zone, d in x["regions"].items():
            rows.append({**fixed, "zone": zone, **d})
    if len(rows) != 81:
        raise ValueError("Incomplete M04 region totals")
    save_table(SHARE / M / "data/grid-fit.csv", rows)
    return audit


def outcomes(area, stage1, receipts):
    yolo = area == "yolo"
    audit = read(y.YOLO / "audit.json") if yolo else fit_mamba()
    fit = {(r["arm"], r["seed"]): r for r in audit["fits"]}
    labels = Y_TAG if yolo else M_TAG
    src = read(ROOT / (area + ".json"))
    if (
        src["source"] != sha(HERE / "sources.json")
        or not src["paired"]
        or src["n_images"] != 5000
    ):
        raise ValueError("Unexpected evaluation dataset")
    scores = src["rows"]
    by_code = {r["code"]: r for r in scores}
    geometry = read(ROOT / ("coverage-" + area + ".json"))
    coverage = {v["code"]: v for v in geometry["rows"]}
    raw = {r["id"]: r for r in stage1["AP"]}
    sport = {k["det"]: k for k in read(ROOT / "baseball.json")["rows"]} if yolo else {}
    output = []
    for r in scores:
        method, seed, c = r["arm"], r["seed"], r["code"]
        if sha(HERE / "scores" / c / "proof.json") != r["scores_sha"]:
            raise ValueError("Stale AP")
        summary = {
            "id": c,
            "method": labels[method],
            "arm": method,
            "seed": seed,
            "new": seed is not None,
            "det": r["det"],
            "pose": r["pose"],
        }
        if seed is None:
            if (
                float(raw[c]["Pose_AP"]) != r["AP"]
                or raw[c]["matches"] != r["matches"]
                or raw[c]["proof"] != r["scores_sha"]
            ):
                raise ValueError(("Different historical control", c))
        else:
            trial = fit[method, seed]
            stage1["QAT"].append(
                train_record(area, r, by_code, trial, receipts, labels[method])
            )
            stage1["AP"].append(score_record(r))
            summary["holdout_nmse"] = (
                trial["curves"][-1][0] if yolo else trial["epochs"][-1]["vector_nmse"]
            )
            if not yolo:
                summary["gt_box_AP"] = trial["confirmation_AP"]
        if not yolo:
            for fam, tag in m.BASELINE.items():
                if method == tag:
                    summary["gt_box_AP"] = audit["parents"][fam]["confirmation_AP"]
        if yolo:
            summary.update({k: v for k, v in r.items() if k.startswith("person_")})
            if r["det"] in sport:
                saved = y.YOLO / "baseball" / (r["det"] + ".json")
                if sha(saved) != sport[r["det"]]["sha256"]:
                    raise ValueError("Different MLB measurement")
                mlb = read(saved)["mlb"]
                if mlb["ball"]["gt"] != 408 or mlb["ball"]["threshold"] != 0.275:
                    raise ValueError("MLB test population changed")
                summary.update(
                    {
                        k: v
                        for k, v in sport[r["det"]].items()
                        if k.startswith(("BBAT_", "MLB_"))
                    }
                )
                summary.update(
                    MLB_ball_AP=100 * mlb["ball_ap"]["AP50_95"],
                    MLB_ball_AP50=100 * mlb["ball_ap"]["AP50"],
                    MLB_ball_AP75=100 * mlb["ball_ap"]["AP75"],
                    MLB_ball_precision=100 * mlb["ball"]["precision"],
                    MLB_ball_recall=100 * mlb["ball"]["recall"],
                    sport_sha256=sha(saved),
                )
        summary.update(
            {
                k: r[k]
                for k in (
                    "s16_bytes",
                    "m04_bytes",
                    "total_bytes",
                    "boxes",
                    "after_nms",
                    "AP",
                    "AP50",
                    "AP75",
                    "AP_M",
                    "AP_L",
                    "AR",
                    "F1",
                    "elbows",
                    "wrists",
                    "det_sha",
                    "pose_sha",
                    "scores_sha",
                    "matches",
                    "kernels_person",
                    "kernels_pose",
                )
            }
        )
        summary.update(
            {
                k: coverage[c][k]
                for k in (
                    "matched",
                    "hit",
                    "recall50",
                    "reached75",
                    "mean_oks_on_matched",
                )
            }
        )
        if coverage[c]["AP"] != r["AP"]:
            raise ValueError("Coverage labels changed")
        output.append(summary)
    save_table(SHARE / SITES[area] / "data" / (TABLES[area] + ".csv"), output)
    return output


def pairings(combined, stage1):
    records = {v["code"]: v for v in combined["rows"]}
    seen = {r["id"]: r for r in stage1["AP"]}
    output = []
    for family, g in combined["comparisons"].items():
        for cell in g["cells"]:
            for s, c, ap in zip(SEEDS, cell["codes"], cell["seeds"], strict=True):
                src = records[c]
                if ap != src["AP"] or src["scores_sha"] != sha(
                    HERE / "scores" / c / "proof.json"
                ):
                    raise ValueError("Changed factorial cell")
                output.append(
                    {
                        "family": family,
                        "condition": cell["condition"],
                        "seed": s,
                        "new": c in combined["additional"],
                        **src,
                    }
                )
    for c, r in records.items():
        if c in combined["additional"]:
            if c in seen:
                raise ValueError("Duplicated score")
            stage1["AP"].append(score_record(r))
        elif seen[c]["matches"] != r["matches"] or float(seen[c]["Pose_AP"]) != r["AP"]:
            raise ValueError("Mismatched reuse")
    if len(records) != 20 or len(output) != 24:
        raise ValueError("Expected 20 unique scores in 24 cells")
    save_table(DATA / "pairs.csv", output)
    return output


def effects(area, group):
    for name, v in group.items():
        if any(not np.isfinite(t) for t in v["seeds"]) or not np.isclose(
            mean(v["seeds"]), v["difference"]
        ):
            raise ValueError(name)
        code = area + "." + name
        if area == "person":
            metric = "Box AP"
        elif area == "external" and name not in ("compact", "balanced", "gt"):
            metric = "PCK"
        else:
            metric = "Pose AP"
        yield {
            "family": area,
            "comparison": name,
            "metric": metric,
            "primary": v["primary"],
            "draw_column": code if v["primary"] else "",
            **{str(s): x for s, x in zip(SEEDS, v["seeds"], strict=True)},
            "mean": v["difference"],
            "coverage_pct": v["confidence"],
            "low": v["ci"][0],
            "high": v["ci"][1],
            "low95": v["ci95"][0],
            "high95": v["ci95"][1],
            **{
                "without_" + str(s): x
                for s, x in zip(SEEDS, v["leave_one_out"], strict=True)
            },
            "without_image_1194": v.get("omit1194"),
        }


def all_effects():
    for area in ("yolo", "person", "mamba", "external"):
        yield from effects(area, read(ROOT / (area + ".json"))["effects"])
    for fam, group in read(ROOT / "combined.json")["comparisons"].items():
        yield from effects("combined." + fam, group["effects"])


def external():
    result = read(ROOT / "external.json")
    det = {r["det"]: r for r in result["person"]}
    rows = []
    for v in result["rows"]:
        ref = det.get(v["det"], {})
        rows.append(
            {
                "input": "annotation" if not ref else "S16",
                "person_AP": ref.get("AP"),
                **v,
            }
        )
    if len(rows) != 22 or len(det) != 3:
        raise ValueError("Missing independent or diagnostic score")
    save_table(SHARE / M / "data/ochuman.csv", rows)
    return rows


def merge():
    prev = legacy()
    tasks = read(y.OUT / "receipts.json")
    ledger = {e["task"]: e for e in tasks}
    if len(ledger) != 215 or any(r["status"] != "done" for r in tasks):
        raise ValueError("Unfinished experiment")
    result = {}
    for area in ("yolo", "mamba"):
        result[area] = outcomes(area, prev, ledger)
    result["combined"] = pairings(read(ROOT / "combined.json"), prev)
    result["external"] = external()
    repair = read(ROOT / "calibration.json")
    known = {r["id"]: r["matches"] for r in prev["AP"]}
    additional = []
    for r in repair["rows"]:
        if r["code"] in known:
            if known[r["code"]] != r["matches"]:
                raise ValueError("Historical control changed")
        else:
            additional.append(score_record(r))
    if {v["id"] for v in additional} != {"r27b-w6467", "r27c-w6467"}:
        raise ValueError("Expected two supplemental scores")
    prev["AP"].extend(additional)
    result["calibration"] = repair
    checks = []
    for f in ("yolo", "mamba"):
        for item in read(ROOT / ("coverage-" + f + ".json"))["comparisons"]:
            checks.append({"area": f, **item})
    save_table(DATA / "coverage.csv", checks)
    estimates = list(all_effects())
    save_table(DATA / "contrasts.csv", estimates)
    for effect in estimates:
        if effect["metric"] == "Pose AP":
            prev["effects"].append({k: effect[k] for k in prev["effects"][0]})
    if (
        len(prev["AP"]) != 181
        or len({r["id"] for r in prev["AP"]}) != 181
        or len(prev["QAT"]) != 75
        or len({r["score_id"] for r in prev["QAT"]}) != 75
        or sum(e["primary"] for e in estimates) != 12
    ):
        raise ValueError("Incomplete or duplicated score table")
    for name in ("AP", "QAT", "effects"):
        save_table(BASE / (name + ".csv"), prev[name])
    bindings = list(linkages())
    ref = next(
        r for r in read(y.OUT / "rtl/binding-reference.json") if r["model"] == "s16"
    )
    for x in repair["bindings"]:
        bindings.append(
            {
                **{k: x[k] for k in bindings[0] if k != "same_sites"},
                "same_sites": x["aliases"] == ref["aliases"],
            }
        )
    if len(bindings) != 44 or len({r["profile"] for r in bindings}) != 44:
        raise ValueError("Incomplete ROM checks")
    save_table(DATA / "rom-profiles.csv", bindings)
    draws = export_draws(ROOT / "paired-draws.csv")
    summary = {
        "source": sha(HERE / "sources.json"),
        "first_stage": prev["checks"],
        "new_jobs": len(tasks),
        "supplementary_jobs": repair["jobs"],
        "new_COCO_scores": 55 + len(additional),
        "supplementary_COCO_scores": len(additional),
        "supplementary_draws_sha": repair["draws"],
        "calibration_reader": sha(DATA / "calibration.json"),
        "new_QAT": 42,
        "new_primary": 12,
        "unique_pose_evaluations": len(prev["AP"]),
        "training_rows": len(prev["QAT"]),
        "external_pose_scores": len(result["external"]),
        "coverage_rows": len(checks),
        "QAT_by_model": dict(Counter(r["model"] for r in prev["QAT"])),
        "same_table_bindings": sum(r["same_rom"] and r["same_sites"] for r in bindings),
        "total_pose_contrasts": len(prev["effects"]),
        "new_contrasts_including_diagnostics": len(estimates),
        "paired_draws_sha": draws,
        "paired_draws": 10000,
        "first_stage_archive": sha(ARCHIVE),
        "AP": sha(BASE / "AP.csv"),
        "effects": sha(BASE / "effects.csv"),
        "QAT": sha(BASE / "QAT.csv"),
    }
    write(BASE / "validation.json", summary, mutable=True)
    print(
        "Merged counts",
        summary["unique_pose_evaluations"],
        summary["training_rows"],
        len(estimates),
    )
    return result


if __name__ == "__main__":
    merge()
