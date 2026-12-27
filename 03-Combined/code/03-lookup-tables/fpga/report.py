"""Check identical vectors and compile post-route evidence for each ROM design."""

import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from final06.protocol import read, sha, write

from .prepare import MODES, RESULT, generate


def find(text, pattern):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        raise ValueError("Missing report field " + pattern)
    return m.group(1)


def row(mode):
    root = RESULT / mode

    def load(f):
        return (root / f).read_text()

    spec = read(root / "design.json")
    with TemporaryDirectory(dir=RESULT) as d:
        generate(mode, Path(d))
        if spec != read(Path(d) / "design.json"):
            raise ValueError("Design does not match inputs")
        for f in Path(d).iterdir():
            if sha(f) != sha(root / f.name):
                raise ValueError(("Changed input", f.name))
    t = spec["test"]
    expect = f"ROM_OK cycles={t['cycles']} valid={t['valid']} continuous={t['unique']} latency={t['latency']}"
    for sim in ("rtl", "post"):
        log = load(sim + ".log")
        if log.count(expect) != 1 or "MISMATCH" in log or "ERROR:" in log:
            raise ValueError((mode, sim))
    util = load("utilization.rpt")

    def count(name):
        return float(
            find(util, r"^\|\s*" + re.escape(name) + r"\s*\|\s*([.0-9]+)\s*\|")
        )

    (a,) = csv.DictReader(load("implementation.tsv").splitlines(), delimiter="\t")
    terms = {k: int(a[k]) for k in ("bram36", "bram18", "carry8", "dsp")}
    terms.update(
        {
            k: int(count(v))
            for k, v in (
                ("lut", "CLB LUTs"),
                ("ff", "Register as Flip Flop"),
                ("uram", "URAM"),
            )
        }
    )
    terms["bram_equiv"] = terms["bram36"] + 0.5 * terms["bram18"]
    if (
        terms["bram_equiv"] != count("Block RAM Tile")
        or terms["carry8"] != count("CARRY8")
        or terms["dsp"] != count("DSPs")
    ):
        raise ValueError("Utilization counters do not agree")
    timing = load("timing.rpt")
    slacks = {k: float(a[k]) for k in ("period_ns", "setup_ns", "hold_ns")}
    success = "All user specified timing constraints are met." in timing
    if slacks["period_ns"] != 4 or success != (min(slacks.values()) >= 0):
        raise ValueError("Clock or timing status changed")
    route = load("route.rpt")

    def nets(what):
        return int(find(route, r"# of " + what + r"\.+\s*:\s*([0-9]+)"))

    total = nets("routable nets")
    unconstrained = re.findall(r"checking \w+ \((\d+)\)", load("constraints.rpt"))
    log = load("run.log")
    if (
        total != nets("fully routed nets")
        or nets("nets with routing errors")
        or not total
        or int(find(load("drc.rpt"), r"Checks found:\s*(\d+)"))
        or len(unconstrained) < 12
        or any(map(int, unconstrained))
        or "CRITICAL WARNING:" in log
        or "ERROR:" in log
        or "ROM_ROUTE setup=" not in log
    ):
        raise ValueError(("Inspect implementation or timing", mode))
    warnings = {
        k: log.count("WARNING: [" + k + "]")
        for k in ("Timing 38-242", "Route 35-197", "Route 35-198", "DRC 23-814")
    }
    files = [
        "design.json",
        "mapped.v",
        "implementation.tsv",
        "utilization.rpt",
        "drc.rpt",
        "route.rpt",
        "timing.rpt",
        "constraints.rpt",
        "rtl.log",
        "post.log",
    ]
    return {
        "mode": mode,
        "part": a["part"],
        "version": a["version"],
        "layout": spec["layout"],
        "delta": sum(int(r["delta"]) for r in spec["tables"]),
        **terms,
        **slacks,
        "constraints_met": success,
        "routed": total,
        "test": t,
        "ooc_warnings": warnings,
        "hashes": {k: sha(root / k) for k in files},
    }


def main():
    rows = [row(m) for m in MODES]
    ref = rows[0]
    for r in rows:
        if any(
            r[k] != ref[k] for k in ("part", "version", "layout", "test", "period_ns")
        ) or r["delta"] != (0 if r is ref else 9):
            raise ValueError("Inconsistent comparisons")
        r["saved_pct"] = 100 * (1 - r["bram_equiv"] / ref["bram_equiv"])
        r["added_lut"] = r["lut"] - ref["lut"]
        r["added_ff"] = r["ff"] - ref["ff"]
        print(
            r["mode"],
            r["bram_equiv"],
            r["lut"],
            r["ff"],
            r["setup_ns"],
            r["hold_ns"],
            r["saved_pct"],
        )
    write(RESULT / "results.json", rows)


if __name__ == "__main__":
    main()
