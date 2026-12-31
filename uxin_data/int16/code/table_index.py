"""Publish the per-table widths and optional validation evidence, never the model weights."""

import csv
import json
import sys
from pathlib import Path

from direct16 import digest, load, read

DEST = Path(__file__).resolve().parents[1]
WORK = DEST.parents[1] / ".work"
PACKAGE = WORK / "quantize/deploy/06-int16"
ROM = PACKAGE / "rom"


def main(verified):
    index = read(ROM / "layout.json")
    records = []
    checks = {}
    for tag, label in (("s16", "YOLO"), ("m04", "MambaPose")):
        tables = load(ROM, tag)
        count = sum(t["count"] for t, _ in tables.values())
        assert count == {"s16": 50220, "m04": 54923}[tag]
        for i, (name, (t, raw)) in enumerate(tables.items(), 1):
            assert len(raw) == t["bytes"]
            records.append(
                {
                    "model": label,
                    "id": ("Y" if tag == "s16" else "M") + f"{i:02d}",
                    "table": name,
                    "entries": t["count"],
                    "offset_B": t["offset"],
                    "storage": "INT16",
                    "size_B": t["bytes"],
                    "polarity": t["polarity"],
                    "logical_min": t["minimum"],
                    "logical_max": t["maximum"],
                    "legacy_bits": t["source_bits"],
                    "max_abs_error": 0,
                    "word_sha256": digest(raw),
                    "legacy_sha256": t["raw_sha256"],
                }
            )
        if verified:
            proof = read(WORK / "verify-int16" / tag / (tag + ".json"))
            expected = read(
                WORK / "quantize/runs/final06/thesis/review/02-lut" / (tag + ".json")
            )
            assert (
                proof["outputs"] == expected["outputs"]
                and proof["qms"] == expected["qms"]
            )
            assert proof["rom"] == index[tag]["sha256"] and proof["bytes"] == 2 * count
            assert (
                proof["tables"] == len(tables)
                and proof["fixed_inputs"] == len(proof["outputs"]) == 12
            )
            assert proof["manifest"] == digest(
                (PACKAGE / ("06-" + tag) / "SHA256SUMS").read_bytes()
            )
            assert all("float" not in x and "complex" not in x for x in proof["dtypes"])
            checks[tag] = proof
    assert len(records) == 25 and sum(r["size_B"] for r in records) == 210286
    assert sum(r["polarity"] == -1 for r in records) == 2
    with (DEST / "tables.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    if verified:
        (DEST / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(len(records), "tables verified", len(checks), "GPU runtime checks")


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--rom-only"]):
        raise SystemExit("Run with --rom-only before GPU verification, otherwise omit")
    main(not sys.argv[1:])
