"""Check the released tables and their plotted numbers with the Python standard library."""

import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = ("person_AP", "ball_AP", "bat_AP")
METHODS = {"backbone": ("N", "C", "LSQ", "W"), "neck": ("N", "C", "LSQ", "H", "W")}
TERNARY = "三元權重"


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    ev = json.loads((ROOT / "audit/evidence.json").read_text())
    full = rows("audit/comparison.csv")
    assert (
        len(full) == 40
        and len({(x["zone"], x["method"], x["bits"]) for x in full}) == 40
    )
    base = ev["backbone"]["records"][0]
    assert base["key"] == "w8_w8_w8_w8"
    for zone in ("backbone", "neck"):
        info = ev[zone]
        expected = {(m, b) for m in METHODS[zone] for b in range(4, 8)} | {(TERNARY, 3)}
        entries = rows(zone + ".csv")
        assert (
            len(entries) == len(expected)
            and {(x["method"], int(x["bits"])) for x in entries} == expected
        )
        refs = {(r["method"], r["bits"], r["variant"]): r for r in info["records"]}
        assert len(refs) == len(info["records"]) == (19 if zone == "backbone" else 27)
        for ref in refs.values():
            k = ref["key"].split("_")
            assert k[2:] == ["w8", "w8"] and (
                k[1] == "w8" if zone == "backbone" else k[0] == "vp6"
            )
            if ref["method"] == "C":
                assert k[int(zone == "neck")] == "vp" + str(ref["bits"])
            if ref["method"] == "H":
                assert zone == "neck"
                assert k[1] == ("nh5" if ref["bits"] == 5 else "vh" + str(ref["bits"]))
            if ref["bits"] == 3:
                assert set(ref["histogram"]) == {"-1", "0", "1"}
            assert sum(ref["histogram"].values()) == ref["weights"]
            assert ref["dev"]["sha256"] != ref["mirror"]["sha256"]
            loss = 0.0
            for v, w in (("dev", 0.65), ("mirror", 0.35)):
                actual, origin = ref[v]["metrics"], base[v]["metrics"]
                assert len(actual) == 8 and actual.keys() == origin.keys()
                drops = [max(0.0, origin[t] - actual[t]) for t in origin]
                loss += w * (sum(drops) / 8 + 0.35 * max(drops))
            assert math.isclose(loss, ref["selection_loss"], abs_tol=1e-10)
        shortlist = [x for x in refs.values() if x["bits"] == 3]
        winner = min(shortlist, key=lambda r: r["selection_loss"])
        assert (
            winner["variant"] == info["ternary"]["selected"] == entries[-1]["variant"]
        )
        index = {(r["method"], int(r["bits"])): r for r in full if r["zone"] == zone}
        for item in entries:
            m, b, v = item["method"], int(item["bits"]), item["variant"]
            src = refs[m, b, v]
            detail = index[m, b]
            assert (
                int(item["qms_bytes"]) == int(detail["qms_bytes"]) == src["qms_bytes"]
            )
            assert int(detail["zone_weight_bytes"]) * 8 == b * src["weights"]
            for col in COLS:
                ap = src["dev"]["metrics"][col]
                mirror = src["mirror"]["metrics"][col]
                assert float(item[col]) == float(detail[col]) == ap
                assert float(detail["mirror_" + col]) == mirror
                assert math.isclose(
                    float(detail["weighted_" + col]),
                    0.65 * ap + 0.35 * mirror,
                    abs_tol=1e-11,
                )
                assert math.isclose(
                    float(detail["delta_" + col]),
                    ap - info["control"][col],
                    abs_tol=1e-11,
                )
        csv_hash = hashlib.sha256((ROOT / (zone + ".csv")).read_bytes()).hexdigest()
        for col in COLS:
            stem = ROOT / "figures" / f"{zone}_{col.lower()}"
            source = f"{zone} {col} {csv_hash}"
            data = stem.with_suffix(".png").read_bytes()
            assert data.startswith(bytes.fromhex("89504e470d0a1a0a"))
            assert source.encode() in data
            svg = ET.parse(stem.with_suffix(".svg"))
            assert svg.findtext(".//{*}description") == source
            assert (
                svg.find(".//{*}path") is not None and svg.find(".//{*}image") is None
            )
        print(
            zone,
            len(entries),
            "configurations,",
            3 * len(entries),
            "AP values and chart sources checked",
        )
    for name in ("ap.pdf", "tables.pdf"):
        assert (ROOT / name).read_bytes().startswith(b"%PDF")


if __name__ == "__main__":
    verify()
