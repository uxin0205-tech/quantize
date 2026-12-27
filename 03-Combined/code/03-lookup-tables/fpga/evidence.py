"""Check complete implementation records and both types of functional simulation."""

import csv
import re

from final06.protocol import read, sha, write
from research06.rom_read import HEADER

from .prepare import MODES, RESULT, SOURCE, data
from .report import find, row


def table_rows():
    rows = []
    for index, (key, spec, width, raw, pair) in enumerate(data()):
        n = len(raw)
        base, deltas = pair or ((), ())
        header = HEADER.size if spec["header"] else 0
        payload = (len(base) * 2 + len(deltas)) if pair else n * (width // 8)
        if pair and (
            not (-128 <= min(deltas) <= max(deltas) <= 127)
            or not all(
                base[i >> spec["shift"]] + d == raw[i] for i, d in enumerate(deltas)
            )
        ):
            raise ValueError("Unrepresentable delta or changed value")
        if payload + header != spec["bytes"]:
            raise ValueError("Unaccounted bytes")
        rows.append(
            {
                "id": index,
                "model": key,
                "table": spec["name"],
                "entries": n,
                "bits": width,
                "raw": spec["raw_bytes"],
                "stored": spec["bytes"],
                "header": header,
                "stride": (1 << spec["shift"]) if pair else None,
                "base_count": len(base),
                "min_delta": min(deltas, default=None),
                "max_delta": max(deltas, default=None),
                "constant": len(set(raw)) == 1,
                "sha256": spec["raw_sha256"],
            }
        )
    return rows


def hierarchy(p):
    lines = (p / "hierarchy.rpt").read_text().splitlines()

    def columns(first):
        (line,) = [s for s in lines if re.match(r"^\|\s*" + first + r"\s*\|", s)]
        return [v.strip() for v in line.split("|")[1:-1]]

    rec = dict(zip(columns("Instance"), columns("dut"), strict=True))
    if rec["Module"] != "lookup":
        raise ValueError(("Missing memory block", p))
    return {
        k: int(rec[v])
        for k, v in (
            ("lut", "Total LUTs"),
            ("ff", "FFs"),
            ("bram36", "RAMB36"),
            ("bram18", "RAMB18"),
            ("dsp", "DSP Blocks"),
            ("uram", "URAM"),
        )
    }


def clock_check(p):
    def contents(f):
        return (p / f).read_text()

    for sim in ("post", "rtl"):
        text = contents(sim + "/result.log")
        if text.count("ROM_CLOCK_OK") != 1 or any(
            x in text for x in ("ERROR:", "Fatal:", "CHECK FAILED")
        ):
            raise ValueError(("Unverified sweep", p, sim))
    routed = contents("route.rpt")

    def nets(k):
        return int(find(routed, r"# of " + k + r"\.+\s*:\s*([0-9]+)"))

    log = contents("run.log")
    checks = re.findall(r"checking \w+ \((\d+)\)", contents("constraints.rpt"))
    if (
        nets("fully routed nets") != nets("routable nets")
        or not nets("fully routed nets")
        or nets("nets with routing errors")
        or len(checks) < 12
        or any(map(int, checks))
        or int(find(contents("drc.rpt"), r"Checks found:\s*(\d+)"))
        or any(
            s in log
            for s in (
                "CRITICAL WARNING:",
                "ERROR:",
                "Route 35-197",
                "Route 35-198",
                "Timing 38-242",
            )
        )
        or "CLOCKED_ROUTE clock=BUFGCE_X0Y86" not in log
    ):
        raise ValueError(("Check constraints or routing", p))
    (line,) = csv.DictReader(contents("clocks.tsv").splitlines(), delimiter="\t")
    timing = {k: float(v) if k != "clock" else v for k, v in line.items()}
    met = "All user specified timing constraints are met." in contents("timing.rpt")
    if (
        line["clock"] != "BUFGCE_X0Y86"
        or timing["period_ns"] != 4
        or (met and min(v for k, v in timing.items() if k.endswith("_ns")) < 0)
    ):
        raise ValueError("Clock or timing summary not supported")
    area = hierarchy(p)
    return {
        **area,
        "bram_equiv": area["bram36"] + area["bram18"] * 0.5,
        **timing,
        "met": met,
        "nets": nets("fully routed nets"),
        "ooc_drc_warning": "DRC 23-814" in log,
        "hierarchy_sha": sha(p / "hierarchy.rpt"),
    }


def checked(mode, record):
    raw = row(mode)
    if any(record[k] != v for k, v in raw.items()) or record["mode"] != mode:
        raise ValueError(("OOC standalone evidence changed", mode))
    p = RESULT / mode / "clocked"
    summary = read(p / "summary.json")
    clock = clock_check(p)
    for f, digest in read(p / "source.json").items():
        if digest != sha(p / f):
            raise ValueError(("Changed inputs", f))
        if f == "walk.svh":
            continue
        parent = SOURCE if f.startswith("clocked") else p.parent
        if sha(parent / f) != digest:
            raise ValueError(("Unexpected source or ROM", f))
    if (
        not clock["met"]
        or any(sha(p / k) != s for k, s in summary["checksums"].items())
        or any(
            clock[k] != v for k, v in summary.items() if k not in ("mode", "checksums")
        )
        or any(clock[k] != record[k] for k in ("bram36", "bram18", "dsp", "uram", "ff"))
        or summary["mode"] != mode
    ):
        raise ValueError(("Clock results differ", mode))
    return {**record, "clocked": {**clock, "checksums": summary["checksums"]}}


def main():
    t = table_rows()
    rows = [
        checked(m, r) for m, r in zip(MODES, read(RESULT / "results.json"), strict=True)
    ]
    ref = rows[0]
    for r in rows:
        if (
            any(
                r[k] != ref[k]
                for k in ("layout", "test", "part", "version", "period_ns")
            )
            or r["delta"] != (9 if r is not ref else 0)
            or not r["constraints_met"]
            or r["test"]["unique"] != sum(x["entries"] for x in t)
            or r["saved_pct"] != 100 * (1 - r["bram_equiv"] / ref["bram_equiv"])
            or r["added_lut"] != r["lut"] - ref["lut"]
            or r["added_ff"] != r["ff"] - ref["ff"]
        ):
            raise ValueError("Unmatched variants")
    pooled = [x for x in t if x["stride"] and not x["constant"]]
    addresses = sum((x["entries"] - 1) // x["stride"] for x in pooled)
    if len(pooled) != 8 or addresses != len(
        (RESULT / "delta_pool/bank_pool.mem").read_text().splitlines()
    ):
        raise ValueError("Pool geometry differs")
    obj = {
        "tables": t,
        "implementations": rows,
        "pooled_tables": len(pooled),
        "pooled_entries": addresses,
        "total_headers": sum(x["header"] for x in t),
        "single_port": True,
        "post_route_functional": True,
        "on_board": False,
    }
    write(RESULT / "evidence.json", obj)
    print(
        "Tables",
        len(t),
        "header bytes",
        obj["total_headers"],
        "pool entries",
        addresses,
    )
    print("Checked", len(rows), "standalone and", len(rows), "clocked deployments")


if __name__ == "__main__":
    main()
