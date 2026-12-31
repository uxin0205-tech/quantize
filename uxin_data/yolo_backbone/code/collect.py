"""Build the Backbone report from verified, original-view S16 evaluations."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DEST = Path(__file__).resolve().parents[1]
PROJECT = DEST.parents[1]
RUNTIME = PROJECT / ".work/quantize"
PREV = RUNTIME / "runs/final06/stepwise"
EXTRA = PROJECT / ".work/backbone_ap"
# Public labels and stable archive keys. The older c-series is a different method.
ARCHIVE_KEYS = {"N": "n", "C": "p", "LSQ": "lsq", "W": "w"}
METHODS = tuple(ARCHIVE_KEYS)
BITS = (7, 6, 5, 4)
AP = ("person_AP", "ball_AP", "bat_AP")
TERNARY = "三元權重"
VARIANTS = {"baware3": "Aware", "btrif3": "Tri+"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_codes(winner):
    """Inspect the actual stored indices, group scales, shifts and bias fields."""
    sys.path.insert(0, str(RUNTIME))
    from bitstorage import decode_groups

    header = read(RUNTIME / "runs/s16/packed_data8/index.json")
    sizes = {e["key"]: math.prod(e["shape"]) for e in header["entries"]}

    def unpack(code):
        with np.load(EXTRA / "bank" / code / "ints.npz", allow_pickle=False) as f:
            fields = dict(f)
        keys = [k.removesuffix("_codec") for k in fields if k.endswith("_codec")]
        assert len(keys) == 54 and sum(sizes[k] for k in keys) == 8724416
        for k in keys:
            group = {
                name: fields.pop(k + "_" + name)
                for name in ("codec", "stream", "mult", "shift")
            }
            assert int(group["codec"].item()) == int(code[-1])
            fields[k + "_indices"] = decode_groups(group, sizes[k])["grid"]
            fields[k + "_mult"] = group["mult"]
            fields[k + "_shift"] = group["shift"]
        return fields

    ternary = unpack(winner)
    codes = set().union(
        *(np.unique(v).tolist() for k, v in ternary.items() if k.endswith("_indices"))
    )
    assert codes == {-1, 0, 1}
    return {"ternary_codes": sorted(codes)}


def select(index, design):
    """Repeat stage 1 scoring. Only the selected ternary method goes into results.csv."""
    prior = [index[m] for m in design["ternary"]]
    best = min(prior, key=lambda r: (r["score"], r["model_bytes"], r["method"]))
    assert best["method"] == "aware"
    alpha = design["original_weight"]
    shortlist = {}
    for code, label in VARIANTS.items():
        views = {}
        for view in ("dev", "mirror"):

            def archive(m, view=view):
                path = PREV / view / (index[m]["key"] + ".json")
                assert digest(path) == index[m]["raw"][view]
                return read(path)

            baseline = archive("w8")
            path = EXTRA / f"{code}-{view}.json"
            row = read(path)
            assert row["view"] == view and row["data"] == baseline["data"]
            assert row["key"] == code + "_w8_w8_w8"
            assert (
                row["bank_hashes"][code]
                == read(EXTRA / "bank" / code / "spec.json")["sha256"]
            )
            if code == "baware3":
                assert row["metrics"] == archive("aware")["metrics"]
            drops = [
                max(0, baseline["metrics"][k] - row["metrics"][k])
                for k in design["columns"]
            ]
            loss = sum(drops) / len(drops) + design["worst_weight"] * max(drops)
            views[view] = {"loss": loss, "raw_sha256": digest(path)}
        score = alpha * views["dev"]["loss"] + (1 - alpha) * views["mirror"]["loss"]
        if code == "baware3":
            assert math.isclose(best["score"], score, abs_tol=1e-10)
        shortlist[code] = {
            "name": label,
            "score": score,
            "model_bytes": row["one_class"]["model_bytes"],
            **views,
        }
    winner = min(
        shortlist, key=lambda k: (shortlist[k]["score"], shortlist[k]["model_bytes"], k)
    )
    return winner, {
        "prior_pool": design["ternary"],
        "prior_best": best["method"],
        "packed_3b": shortlist,
        "selected": VARIANTS[winner],
    }


def main():
    config = read(PREV / "design.json")
    design = config["design"]
    for file, checksum in config["sources"].items():
        assert digest(RUNTIME / file) == checksum, file
    protocol = digest(PREV / "design.json")
    decision = read(PREV / "decisions/free-1.json")
    assert decision["zone"] == "backbone" and decision["stage"] == 1
    index = {v["method"]: v for v in [decision["control"], *decision["ranking"]]}
    control = read(PREV / "dev" / (design["initial"] + ".json"))
    winner, selection = select(index, design)
    data = control["data"]
    assert (data["person"], data["bbat"]) == (384, 600)
    w8 = control["bank_hashes"]["w8"]
    rows = []
    audit = []
    requests = [(m, b, key + str(b)) for m, key in ARCHIVE_KEYS.items() for b in BITS]
    requests.append((TERNARY, 3, winner))
    for method, bits, key in requests:
        old = key in index
        code = "v" + key if old else key if method == TERNARY else "b" + key
        if old:
            entry = index[key]
            path = PREV / "dev" / (entry["key"] + ".json")
            assert entry["bits"] == bits and digest(path) == entry["raw"]["dev"]
        else:
            path = EXTRA / (code + "-dev.json")
        row = read(path)
        if old:
            assert row["identity"]["design"] == protocol
            assert row["one_class"]["sha256"] == entry["payload"]
        assert row["view"] == "dev" and row["data"] == data and row["model"] == "s16"
        assert row["policy"] == dict(control["policy"], backbone=code)
        assert row["key"] == code + "_w8_w8_w8" and row["bank_hashes"]["w8"] == w8
        assert row["one_class"]["source_sha256"] == row["payload_sha256"]
        folder = (PREV if old else EXTRA) / "bank" / code
        spec = read(folder / "spec.json")
        assert spec["bits"] == bits and spec["base_sha256"] == w8
        assert spec["recipe"]["protocol" if old else "source"] == protocol
        assert digest(folder / "ints.npz") == row["bank_hashes"][code] == spec["sha256"]
        values = {m: row["metrics"][m] for m in AP}
        assert all(0 <= v <= 100 for v in values.values())
        rows.append(
            {
                "method": method,
                "bits": bits,
                **values,
                "source": "archive" if old else "new",
                "run": code,
            }
        )
        audit.append(
            {
                "run": code,
                "path": str(path.relative_to(PROJECT)),
                "raw_sha256": digest(path),
                "weights_sha256": spec["sha256"],
                "one_class_sha256": row["one_class"]["sha256"],
                **values,
            }
        )
    assert len({(r["method"], r["bits"]) for r in rows}) == 17 and len(rows) == 17
    assert sum(r["source"] == "archive" for r in rows) == 14
    inspection = check_codes(winner)
    with (DEST / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    detail = {
        "model": "s16",
        "view": "dev",
        "metric": "bbox AP50:95 x 100",
        "activation": design["A"],
        "design_sha256": protocol,
        "other_regions_w8_sha256": w8,
        "data": data,
        "ternary_selection": selection,
        "check_codes": inspection,
        "results": audit,
    }
    (DEST / "provenance.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2) + "\n"
    )
    print("Verified all 17 rows.", selection["selected"])


if __name__ == "__main__":
    main()
