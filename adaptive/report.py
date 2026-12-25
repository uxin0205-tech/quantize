"""Rebuild machine-readable research results without CUDA or a source checkpoint."""

import argparse
import csv
import json
from pathlib import Path

from region_layout import REGIONS, ROOT, read, write
from report_results import score

from .data import digest, study
from .dev import BASE
from .formal import validate
from .package import verify_bundle
from .selection import validated, verify_ledgers, widths
from .storage import Bank


def summary(tag, key):
    if tag == "s16":
        parts = {
            k: score(
                tag, f"adaptive/formal/{key}/{k}", "integer" if k == "person" else None
            )
            for k in ("bbat", "person", "mlb", "mlb_A", "mlb_B", "mlb_val")
        }
        b = parts["bbat"]
        pt = b["endpoints"]
        values = {
            "ball_AP": b["ball"]["AP"],
            "ball_F1": b["ball"]["F1"],
            "bat_AP": b["bat"]["AP"],
            "bat_F1": b["bat"]["F1"],
            "endpoints": 100 * pt["point10"] / pt["visible"],
            "point10": pt["point10"],
            "person_AP": parts["person"]["person_AP"],
            "mlb_AP": parts["mlb"]["ball"]["AP"],
            "mlb_F1": parts["mlb"]["ball"]["F1"],
        }
        for part in ("val", "A", "B"):
            for m in ("AP", "F1"):
                values[f"mlb_{part}_{m}"] = parts["mlb_" + part]["ball"][m]
        return values, parts
    row = score(tag, f"adaptive/formal/{key}/coco")
    stats = read(study(tag) / "formal" / key / "coco/scores.json")["results"]["scores"]
    row.update(AP_M=stats["AP (M)"], AP_L=stats["AP (L)"], AR=stats["AR"])
    return {
        k: row[k] for k in ("AP", "AP50", "AP75", "AP_M", "AP_L", "AR", "saturations")
    }, {"coco": row}


def metadata(bank, key, row, bytes0):
    return {
        "key": key,
        "bits": "/".join(str(d) for d in widths(bank, key)),
        "model_bytes": row["model_bytes"],
        "saved_pct": 100 * (1 - row["model_bytes"] / bytes0),
        "mean_bits": row["matrix_mean_bits"],
        "payload_sha256": row["payload_sha256"],
    }


def check_differences(name, doc, formal, lock):
    from .selection import s16_pairs

    for tier, (chosen, choices) in s16_pairs(lock).items():
        for what, key in choices.items():
            label = tier + "_minus_" + what
            for field, result in doc[label].items():
                column = field if name != "mlb" else "mlb_" + field.split("_")[-1]
                diff = formal[chosen][column] - formal[key][column]
                if abs(result["difference"] - diff) > 1e-7:
                    raise ArithmeticError((name, label, column, diff, result))


def collect(tag):
    root = study(tag)
    bank = Bank(tag)
    lock = verify_ledgers(tag)
    validate(tag, lock["formal_keys"], done=True)
    data = validated(bank)
    # M04's mirror/ is a separate codebook study. Only S16 locks flipped inputs.
    mirror = validated(bank, "mirror") if "mirror" in lock["ledgers"] else {}
    confirm = validated(bank, "confirmation") if tag == "m04" else {}
    bs = data[BASE]["model_bytes"]
    chosen = {v["key"]: tier for tier, v in lock["chosen"].items()}
    if tag == "s16":
        for tier, ranking in lock["decision"]["losses"].items():
            for k, val in ranking.items():
                if abs(0.65 * data[k]["loss"] + 0.35 * mirror[k]["loss"] - val) > 1e-10:
                    raise ArithmeticError(k)
            first = min(ranking, key=lambda k: (ranking[k], data[k]["model_bytes"], k))
            if first != lock["chosen"][tier]["key"]:
                raise ValueError("Incomplete decision replay")
    dev = {}
    methods = {}
    for key, row in data.items():
        meta = metadata(bank, key, row, bs)
        alt = mirror.get(key, {})
        dev[key] = {
            **meta,
            "selected": chosen.get(key),
            "loss": row["loss"],
            **row["metrics"],
        }
        if tag == "s16":
            dev[key].update(
                mirror_loss=alt.get("loss"),
                decision=next(
                    (r[key] for r in lock["decision"]["losses"].values() if key in r),
                    None,
                ),
            )
            for field in row["metrics"]:
                dev[key]["mirror_" + field] = alt.get("metrics", {}).get(field)
        else:
            dev[key].pop("loss")
            dev[key].update(
                confirmation_AP=confirm.get(key, {}).get("metrics", {}).get("AP"),
                decision=next(
                    (d[key] for d in lock["decision"]["scores"].values() if key in d),
                    None,
                ),
                saturations=row["saturations"],
                confirmation_saturations=confirm.get(key, {}).get("saturations"),
            )
        for m in key.split("_"):
            if m not in methods:
                ref = bank.info(m)
                methods[m] = {k: v for k, v in ref.items() if k != "base_sha256"}
    if (
        len(dev) != lock["development"]
        or len({r["payload_sha256"] for r in dev.values()}) != lock["unique_payloads"]
    ):
        raise ValueError("Development coverage")
    formal, detail = {}, {}
    for key in lock["formal_keys"]:
        v, parts = summary(tag, key)
        meta = metadata(bank, key, data[key], bs)
        formal[key] = {**meta, "selected": chosen.get(key), **v}
        detail[key] = parts
    paired = read(root / "paired.json")
    if tag == "s16":
        paired["person"] = read(root / "paired_person.json")
        for name in ("bbat", "mlb", "person"):
            check_differences(name, paired[name], formal, lock)
        if any(
            abs(formal[BASE][metric] - v) > 0.001
            for metric, v in (
                ("ball_AP", 51.054),
                ("person_AP", 64.002),
                ("mlb_AP", 20.216),
            )
        ):
            raise ValueError("Previous benchmark disagrees")
    bundle = ROOT / "release_adaptive"
    checksum = verify_bundle(tag, bundle)
    for key, tier in chosen.items():
        if (
            digest(bundle / tag / "weights" / tier / "weights.bin")
            != formal[key]["payload_sha256"]
        ):
            raise ValueError("ZIP weights")
    out = {
        "tag": tag,
        "chosen": {tier: key for key, tier in chosen.items()},
        "controls": lock["controls"],
        "comparisons": lock["comparisons"],
        "selection": lock["decision"],
        "zones": bank.counts,
        "development": dev,
        "unique": lock["unique_payloads"],
        "methods": methods,
        "formal": formal,
        "details": detail,
        "paired": paired,
        "catalog": read(root / "catalog.json"),
        "benchmark": read(root / "benchmark.json"),
        "archive_sha256": checksum,
    }
    if tag == "s16":
        out["size_analysis"] = read(root / "sizes.json")
        out["mlb_A_jpeg"] = read(root / "jpeg_diagnostic.json")
        out["reference_archive_sha256"] = verify_bundle("s16-6656", bundle)
    else:
        from .m04_report import extras

        extras(bank, out)
        out["reference_archive_sha256"] = verify_bundle("m04-3338", bundle)
    return out


def export(tag, out):
    results = collect(tag)
    out.mkdir(exist_ok=True, parents=True)
    write(out / (tag + "-adaptive-results.json"), results)
    for stage in ("development", "formal"):
        rows = results[stage]
        with (out / (tag + "-adaptive-" + stage + ".csv")).open(
            "x", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[BASE]))
            writer.writeheader()
            writer.writerows(rows.values())
    template = (ROOT / "adaptive/explorer.html").read_text()
    public = {
        k: results[k]
        for k in (
            "tag",
            "chosen",
            "controls",
            "zones",
            "formal",
            "development",
            "unique",
            "benchmark",
        )
    }
    if tag == "m04":
        from .m04_report import interactive

        public.update(interactive(results))
    public["explain"] = {
        m: obj.get("recipe", {}).get("parent", "")
        for m, obj in results["methods"].items()
    }
    blob = json.dumps(public, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    if template.count("__DATA__") != 1:
        raise ValueError("Missing template marker")
    with (out / (tag + "-adaptive.html")).open("x") as file:
        file.write(template.replace("__DATA__", blob))
    print(
        tag,
        len(results["development"]),
        len(results["formal"]),
        results["chosen"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    p.add_argument("--out", default=ROOT / "docs", type=Path)
    a = p.parse_args()
    export(a.tag, a.out)
