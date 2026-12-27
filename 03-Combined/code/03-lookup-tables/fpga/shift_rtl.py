"""Matched timing and resource experiment for the two new right-shift variations."""

import argparse
import csv

from final06.protocol import read, sha, write

from ..share import DATA, save_table
from . import ports, shape_rtl, shapes, shift
from .prepare import RESULT, SOURCE, data
from .shift_read import ShiftReader
from .summarize import subtotal

FOLDER = RESULT / "shift"
ORD = ("global", "shift", "global_xy", "shift_xy")


def lane():
    text = (SOURCE / "shape_lane.sv").read_text()
    old = "  wire [7:0] residual=delta ^ {8{complement}};"
    if text.count(old) != 1:
        raise ValueError("Unexpected input stage")
    return text.replace(
        old,
        """  reg [1:0] amount;
  always @(posedge clk) amount <= pointer[12:11];
  wire signed [7:0] shifted = $signed(delta) >>> amount;
  wire [7:0] residual=shifted ^ {8{complement}};""",
    )


def sources():
    proof = read(DATA / "shift.json")
    if (
        proof["prior"] != sha(DATA / "shapes.csv")
        or proof["result"] != sha(DATA / "shift.csv")
        or any(sha(SOURCE / k) != v for k, v in proof["sources"].items())
    ):
        raise ValueError("Shift compression inputs changed")
    with (DATA / "shift.csv").open(encoding="utf-8-sig") as f:
        rows = {r["mode"]: r for r in csv.DictReader(f)}
    if set(rows) != set(ORD):
        raise ValueError("Incomplete shift experiment")
    for mode, r in rows.items():
        p = (
            shift.OUT / (mode + ".qds")
            if mode in shift.METHODS
            else shapes.RESULT / (mode + "-16.qdr")
        )
        if sha(p) != r["sha256"] or p.stat().st_size != int(r["bytes"]):
            raise ValueError("Wrong image")
    return proof, rows


def prepare(mode, n, s):
    proof, _ = sources()
    path = shift.OUT / (mode + ".qds")
    folder = FOLDER / f"n{n}s{s}" / mode
    folder.mkdir(parents=True, exist_ok=True)
    d = ShiftReader(path.read_bytes())
    if (
        d.mode != mode
        or len(d.delta) > 2048 * 16
        or d.verify([v[3] for v in data()]) != (proof["verified"], proof["raw_sha256"])
    ):
        raise ValueError("Incorrect QDS1 image")
    shape_rtl.encode_text(d, lane(), folder)
    return shape_rtl.harness(folder, mode, n, s, path)


def publish():
    _, examples = sources()
    controls = read(DATA / "shape-rtl.json")
    first = {r["qdr"] for r in controls["cases"]}
    rows = []
    docs = []
    for n, s in shape_rtl.CASES:
        common = None
        base = None
        for mode in ORD:
            fresh = mode in shift.METHODS
            root = FOLDER if fresh else shape_rtl.FOLDER
            folder = root / f"n{n}s{s}" / mode
            doc = read(folder / "source.json")
            r = ports.checked(folder, doc)
            if (
                r != read(folder / "summary.json")
                or r["qdr"] != examples[mode]["sha256"]
            ):
                raise ValueError("Stale summary")
            harness = {
                k: v
                for k, v in doc["files"].items()
                if k
                in (
                    "wrapper.sv",
                    "ports.svh",
                    "clocked.sv",
                    "clocked_tb.sv",
                    "clocked.xdc",
                    "clocked.tcl",
                    "suffix.mem",
                    "next_bounds.svh",
                    "routing.svh",
                    "raw_blocks.mem",
                )
            }
            if len(harness) != 10:
                raise ValueError("Verification harness missing")
            cases = (r["core_cycles"], r["valid"], r["sites"], r["vectors"], harness)
            if not fresh:
                if r["qdr"] not in first or r not in controls["cases"]:
                    raise ValueError("Control was not measured")
                common = cases
                base = doc
            else:
                if cases != common:
                    raise ValueError("Different control conditions")
                # The small tables, numerical path outside the new right shift, and
                # exception memory must remain bitwise identical for each pair.
                for name, v in base["files"].items():
                    if name in (
                        "lane.svh",
                        "memories.svh",
                        "directory.mem",
                        "patterns.mem",
                    ):
                        continue
                    if doc["files"].get(name) != v:
                        raise ValueError(("Changed control", name))
                docs.append(r)
            rows.append(
                {
                    "design": mode,
                    "ports": n,
                    "ports_per_copy": s,
                    "bytes": r["storage"],
                    "valid": r["valid"],
                    "core_cycles": r["core_cycles"],
                    **subtotal(r),
                }
            )
    save_table(DATA / "shift-rtl.csv", rows)
    write(
        DATA / "shift-rtl.json",
        {
            "cases": docs,
            "control": sha(DATA / "shape-rtl.json"),
            "format": sha(DATA / "shift.json"),
            "generator": sha(SOURCE / "shift_rtl.py"),
            "lane": sha(SOURCE / "shape_lane.sv"),
            "harness": sha(SOURCE / "shape_rtl.py"),
            "summary": sha(DATA / "shift-rtl.csv"),
        },
    )
    print("Matched shift tests", len(docs), "new", len(rows), "with controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--rtl", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--mode", choices=shift.METHODS)
    parser.add_argument("--case", choices=("11", "22", "42"))
    args = parser.parse_args()
    if not args.publish:
        for n, s in shape_rtl.CASES:
            if args.case and args.case != f"{n}{s}":
                continue
            for mode in shift.METHODS:
                if args.mode and args.mode != mode:
                    continue
                folder, doc = prepare(mode, n, s)
                if not args.inputs:
                    ports.execute(folder, doc, args.rtl)
    if args.publish or not (args.inputs or args.rtl or args.mode or args.case):
        publish()


if __name__ == "__main__":
    main()
