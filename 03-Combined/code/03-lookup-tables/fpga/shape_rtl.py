"""Synthesize the primary 16-entry QDR1 comparisons from their actual serialized bytes."""

import argparse
import csv
import shutil
import struct

from final06.protocol import read, sha, write

from ..share import DATA, save_table
from . import ports, shapes
from .prepare import RESULT, SOURCE, data, hexword
from .shape_read import KINDS, LONG, Decoder
from .summarize import subtotal

CASES = ((1, 1), (2, 2), (4, 2))
FOLDER = RESULT / "dictionary"


def encode_text(d, lane, folder):
    """Use aligned table bases so address construction adds no variable-width adder."""
    declarations = []
    route = [
        "reg [15:0] direct;",
        "reg selected;",
        "always_comb begin",
        "  selected=0;",
        "  group_addr=0;",
        "  case(id)",
    ]
    fixed = []
    mux = []
    switches = []

    def bank(name, image, bits, style="block"):
        if bits not in (8, 16, 32) or len(image) % (bits // 8):
            raise ValueError("Bad bank width")
        fmt = {8: "B", 16: "H", 32: "I"}[bits]
        words = [x[0] for x in struct.iter_unpack("<" + fmt, image)]
        (folder / (name + ".mem")).write_text(
            "".join(hexword(bits, v) + "\n" for v in words)
        )
        declarations.extend(
            [
                f'(* rom_style="{style}" *) reg [{bits - 1}:0] {name} [0:{len(words) - 1}];',
                f'initial $readmemh("{name}.mem", {name});',
            ]
        )

    if d.shift != 4 or d.family not in shapes.HARDWARE:
        raise ValueError("Unsupported fixed design")
    bank("directory", d.index, 16 if d.literal else 32)
    bank("raw_blocks", d.wide, 16)
    wbits = (len(d.wide) // 32 - 1).bit_length()
    switches.append(f"`define WSIZE {wbits}")
    if d.literal:
        switches.append("`define ORIGINAL_BLOCKS")
    else:
        dbits = (len(d.delta) // 16 - 1).bit_length()
        bank("patterns", d.delta, 8)
        switches.append(f"`define DSIZE {dbits}")
        if d.family == "global_xy":
            switches.append("`define SYMMETRY")
    for i, (kind, n, ptr, tail, _) in enumerate(d.tables):
        fixed.append(
            f"always @(posedge clk) hit[{i}] <= !reset && start && id==5'd{i} && addr<16'd{n};"
        )
        if i in LONG:
            if n <= 1 or n - 1 & (n - 2) or ptr & ((n - 1) // 16 - 1):
                raise ValueError("Misaligned tile")
            last = n - 1
            sel = f"(addr<16'd{last})"
            route.append(
                f"   5'd{i}: begin selected={sel}; group_addr=13'd{ptr} | addr[{last.bit_length() - 2}:4]; end"
            )
            expr = "32'h" + hexword(32, tail)
        else:
            name = KINDS[kind]
            bits = 8 if name in ("int8", "biased8") else 16
            key = f"b{i}"
            # The endpoint of scan_nodes is a constant in the matched controls.
            clip = bool(n > 2 and not (n - 1) & (n - 2))
            depth = n - int(clip)
            bank(key, d.fixed[ptr : ptr + depth * (bits // 8)], bits, "distributed")
            reg = key + "_q"
            fixed.append(f"reg [{bits - 1}:0] {reg};")
            fixed.append(
                f"always @(posedge clk) if(id==5'd{i}) {reg} <= {key}[addr[{(depth - 1).bit_length() - 1}:0]];"
            )
            if name in ("int8", "int16"):
                expr = (
                    "{{"
                    + str(32 - bits)
                    + "{"
                    + reg
                    + f"[{bits - 1}]"
                    + "}},"
                    + reg
                    + "}"
                )
            else:
                expr = (
                    "{"
                    + str(32 - bits)
                    + "'d0, ("
                    + reg
                    + f" ^ {bits}'h"
                    + hexword(bits, 1 << (bits - 1))
                    + ")}"
                )
            if clip:
                fixed.extend(
                    [
                        f"reg tail{i};",
                        f"always @(posedge clk) tail{i} <= (addr==16'd{depth});",
                    ]
                )
                expr = (
                    f"(tail{i} ? 32'h{hexword(32, d.value(i, n - 1))} : " + expr + ")"
                )
        mux.append(f"({{32{{hit[{i}]}}}} & {expr})")
    route.extend(
        [
            "   default: group_addr=0;",
            "  endcase",
            "end",
            *fixed,
            "wire [31:0] literals = " + " |\n".join(mux) + ";",
        ]
    )
    (folder / "routing.svh").write_text("\n".join(route) + "\n")
    (folder / "memories.svh").write_text("\n".join(declarations) + "\n")
    (folder / "lane.svh").write_text("\n".join(switches) + "\n" + lane)


def prepare(mode, n, s):
    folder = FOLDER / f"n{n}s{s}" / mode
    folder.mkdir(parents=True, exist_ok=True)
    archive = shapes.RESULT / f"{mode}-16.qdr"
    entry = read(DATA / "shapes.json")
    with (DATA / "shapes.csv").open(encoding="utf-8-sig") as f:
        (row,) = [
            x for x in csv.DictReader(f) if x["mode"] == mode and x["width"] == "16"
        ]
    if (
        row["sha256"] != sha(archive)
        or entry["sweep"] != sha(DATA / "shapes.csv")
        or entry["design"] != sha(SOURCE / "SHAPES.md")
    ):
        raise ValueError("Unverified storage variant")
    d = Decoder(archive.read_bytes())
    if d.family != mode or d.verify([k[3] for k in data()]) != (
        105143,
        entry["raw_sha256"],
    ):
        raise ValueError("Archived arrays changed")
    encode_text(d, (SOURCE / "shape_lane.sv").read_text(), folder)
    return harness(folder, mode, n, s, archive)


def harness(folder, mode, n, s, archive):
    """Keep driver, test sequence and timing constraints identical across decoders."""
    for a, b in (
        ("ports.sv", "wrapper.sv"),
        ("ports_io.sv", "clocked.sv"),
        ("ports_tb.sv", "clocked_tb.sv"),
        ("clocked.tcl", "clocked.tcl"),
        ("clocked.xdc", "clocked.xdc"),
    ):
        shutil.copyfile(SOURCE / a, folder / b)
    test = ports.vectors(folder, n)
    params = {
        **test.pop("driver"),
        "NPORT": n,
        "SHARE": s,
        "VECTORS": test["cycles"],
        "NVALUES": test["sites"],
        "EXPECTED": test["valid"],
        "DELAY": 3,
    }
    (folder / "ports.svh").write_text(
        "".join(f"`define {k} {v}\n" for k, v in params.items())
    )
    doc = {
        "mode": mode,
        "ports": n,
        "ports_per_copy": s,
        "core_cycles": 3,
        "registered_cycles": 5,
        "qdr": sha(archive),
        "storage": len(archive.read_bytes()),
        **test,
        "files": {
            p.name: sha(p)
            for p in sorted(folder.iterdir())
            if p.suffix in (".sv", ".svh", ".mem", ".xdc", ".tcl")
        },
    }
    if (folder / "summary.json").is_file() and read(folder / "source.json") != doc:
        raise ValueError("Changed inputs")
    write(folder / "source.json", doc)
    return folder, doc


def publish():
    from . import width

    rows = []
    docs = []
    baseline = {}
    for n, s in CASES:
        for root, mode in [(width.FOLDER, "literal"), (width.FOLDER, "delta_pool")] + [
            (FOLDER, key) for key in shapes.HARDWARE
        ]:
            folder = root / f"n{n}s{s}" / mode
            doc = read(folder / "source.json")
            r = ports.checked(folder, doc)
            if r != read(folder / "summary.json"):
                raise ValueError("Unverified implementation")
            if root == width.FOLDER and mode == "literal":
                baseline[n, s] = doc
            anchor = baseline[n, s]
            if any(
                doc[k] != anchor[k]
                for k in (
                    "valid",
                    "ports",
                    "ports_per_copy",
                    "core_cycles",
                    "sites",
                    "vectors",
                )
            ):
                raise ValueError("Mismatched controls")
            for f in (
                "wrapper.sv",
                "ports.svh",
                "clocked.sv",
                "clocked_tb.sv",
                "clocked.xdc",
                "clocked.tcl",
                "suffix.mem",
                "next_bounds.svh",
            ):
                if doc["files"][f] != anchor["files"][f]:
                    raise ValueError(("Test harness changed", f))
            if root != width.FOLDER:
                if r["qdr"] != sha(shapes.RESULT / f"{mode}-16.qdr"):
                    raise ValueError("Wrong QDR image")
                docs.append(r)
            summary = subtotal(r)
            summary.update(
                ports=n,
                ports_per_copy=s,
                core_cycles=3,
                valid=r["valid"],
                design=("narrow_" if root == width.FOLDER else "shared_") + mode,
            )
            rows.append(summary)
    save_table(DATA / "shape-rtl.csv", rows)
    write(
        DATA / "shape-rtl.json",
        {
            "cases": docs,
            "control": sha(DATA / "width.json"),
            "layout": sha(DATA / "shapes.json"),
            "source": sha(SOURCE / "shape_lane.sv"),
        },
    )
    print(
        "Checks",
        len(rows),
        "including controls. Timing met",
        sum(r["met"] for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rtl", action="store_true")
    p.add_argument("--inputs", action="store_true")
    p.add_argument("--publish", action="store_true")
    p.add_argument("--case", choices=("11", "22", "42"))
    p.add_argument("--mode", choices=shapes.HARDWARE)
    opt = p.parse_args()
    if not opt.publish:
        for n, s in CASES:
            if opt.case and opt.case != f"{n}{s}":
                continue
            for mode in shapes.HARDWARE:
                if opt.mode and opt.mode != mode:
                    continue
                folder, doc = prepare(mode, n, s)
                if not opt.inputs:
                    ports.execute(folder, doc, opt.rtl)
    if not (opt.rtl or opt.inputs or opt.mode or opt.case):
        publish()


if __name__ == "__main__":
    main()
