"""Hold the 32-bit per-group directory on a fixed number of dual-port RAMB36E2s."""

import argparse
import re
import shutil
import struct
from collections import Counter
from pathlib import Path

from final06.protocol import read, sha, write

from ..share import DATA, save_table
from . import ports, shape_rtl, shapes, shift, shift_rtl
from .latency import replace_exact
from .prepare import RESULT, SOURCE
from .summarize import subtotal

FOLDER = RESULT / "matched"
CASES = shape_rtl.CASES
MODES = shift_rtl.ORD
DOC = SOURCE / "MATCHED.md"


def image(s):
    v = [int(x, 16) for x in s.splitlines()]
    if len(v) != 6400 or max(v) >= 1 << 32 or min(v) < 0:
        raise ValueError("Different address map")
    v.extend([0] * 1792)
    rebuilt = [0] * 8192
    sets = []
    for k in range(8):
        words = []
        for off in range(0, 8192, 64):
            raw = sum(((v[off + i] >> (4 * k)) & 15) << (4 * i) for i in range(64))
            word = f"{raw:064x}"
            words.append(f".INIT_{off // 64:02X}(256'h{word})")
            for i, nibble in enumerate(reversed(word)):
                rebuilt[off + i] |= int(nibble, 16) << (4 * k)
        sets.append(",\n".join(words))
    if v != rebuilt:
        raise ValueError("Address plane reconstruction failed")
    return sets, struct.pack("<6400I", *rebuilt[:6400])


def implementation(s, share):
    if share not in (1, 2):
        raise ValueError("One or two simultaneous reads")
    configs, raw = image(s)
    outs = ["wire [12:0] map_addr [0:1];", "wire [31:0] map_word [0:1];"]
    if share == 1:
        outs.append("assign map_addr[1]=13'b0;")
    for k, ini in enumerate(configs):
        outs.append(f"""
wire [31:0] extract_a_{k},extract_b_{k};
(* DONT_TOUCH="yes" *) RAMB36E2 #(
   .DOA_REG(0),.DOB_REG(0),
   .READ_WIDTH_A(4),.WRITE_WIDTH_A(4),.READ_WIDTH_B({4 if share == 2 else 0}),.WRITE_WIDTH_B({4 if share == 2 else 0}),
   {ini}
) fixed_directory_{k} (
   .CLKARDCLK(clk),.CLKBWRCLK(clk),.SLEEP(1'b0),
   .ADDRARDADDR({{map_addr[0],2'b00}}),.ADDRBWRADDR({{map_addr[1],2'b00}}),
   .ADDRENA(1'b1),.ADDRENB(1'b1),.ENARDEN(1'b1),.ENBWREN(1'b{share - 1}),
   .RSTRAMARSTRAM(1'b0),.RSTRAMB(1'b0),.RSTREGARSTREG(1'b0),.RSTREGB(1'b0),
   .REGCEAREGCE(1'b1),.REGCEB(1'b1),.WEA(4'b0),.WEBWE(8'b0),
   .DINADIN(32'b0),.DINBDIN(32'b0),.DINPADINP(4'b0),.DINPBDINP(4'b0),
   .DOUTADOUT(extract_a_{k}),.DOUTBDOUT(extract_b_{k}),
   .CASDINPA(4'b0),.CASDINPB(4'b0),.CASDINA(32'b0),.CASDINB(32'b0),
   .CASDIMUXA(1'b0),.CASDIMUXB(1'b0),.CASDOMUXA(1'b0),.CASDOMUXB(1'b0),
   .CASDOMUXEN_A(1'b1),.CASDOMUXEN_B(1'b1),.CASINDBITERR(1'b0),.CASINSBITERR(1'b0),
   .CASOREGIMUXA(1'b0),.CASOREGIMUXB(1'b0),.CASOREGIMUXEN_A(1'b1),.CASOREGIMUXEN_B(1'b1),
   .INJECTSBITERR(1'b0),.INJECTDBITERR(1'b0),.ECCPIPECE(1'b0)
);
assign map_word[0][{k * 4}+:4]=extract_a_{k}[3:0];
assign map_word[1][{k * 4}+:4]=extract_b_{k}[3:0];""")
    return "\n".join(outs) + "\n", raw


def control(mode, n, s):
    origin = shift_rtl.FOLDER if mode in shift.METHODS else shape_rtl.FOLDER
    return origin / f"n{n}s{s}" / mode


def prepare(mode, n, s):
    ref = control(mode, n, s)
    src = read(ref / "source.json")
    approved = read(ref / "summary.json")
    if ports.checked(ref, src) != approved:
        raise ValueError("Control is not verified")
    target = FOLDER / ref.parent.name / mode
    target.mkdir(exist_ok=True, parents=True)
    for path in src["files"]:
        if path not in ("lane.svh", "memories.svh"):
            shutil.copyfile(ref / path, target / path)
    mem = (ref / "memories.svh").read_text()
    old = '(* rom_style="block" *) reg [31:0] directory [0:6399];\ninitial $readmemh("directory.mem", directory);\n'
    fragment, raw = implementation((ref / "directory.mem").read_text(), s)
    archive = (
        shift.OUT / (mode + ".qds")
        if mode in shift.METHODS
        else shapes.RESULT / f"{mode}-16.qdr"
    )
    if sha(archive) != src["qdr"] or archive.read_bytes()[432 : 432 + len(raw)] != raw:
        raise ValueError("Mismatch with original compressed table")
    (target / "memories.svh").write_text(replace_exact(mem, old, fragment))
    lane = (ref / "lane.svh").read_text()
    lane = replace_exact(
        lane,
        "reg [31:0] descriptor;",
        "wire [31:0] descriptor=map_word[side];\nassign map_addr[side]=group_addr;",
    )
    lane = replace_exact(lane, "  descriptor <= directory[group_addr];\n", "")
    (target / "lane.svh").write_text(lane)
    doc = src | {
        "control": sha(ref / "summary.json"),
        "document": sha(DOC),
        "files": {k: sha(target / k) for k in src["files"]},
    }
    if (target / "summary.json").is_file() and doc != read(target / "source.json"):
        raise ValueError("Different compiled design")
    write(target / "source.json", doc)
    return target, doc


def fixed_copies(net, n, s):
    body = net.read_text().split("module lookup\n")[1].split("endmodule")[0]
    seen = Counter()
    for inst in body.split("RAMB36E2 #(")[1:]:
        first = inst.split(";", 1)[0]
        head, _, _ = first.partition(".ADDRARDADDR(")
        name = re.search(r"fixed_directory_([0-7])\s*\(\s*$", head)
        if name:
            a, b = [
                re.search(r"\.READ_WIDTH_" + t + r"\((\d+)\)", head) for t in ("A", "B")
            ]
            if int(a[1]) != 4 or int(b[1]) != 4 * (s - 1):
                raise ValueError("Wrong number of RAM ports")
            seen[int(name[1])] += 1
    if seen != Counter({k: n // s for k in range(8)}):
        raise ValueError(("Unexpected mapped directory", seen))
    return seen.total()


def mapping(folder, n):
    report = folder / "run.log"
    rows = []
    for line in report.read_text().splitlines():
        columns = [s.strip() for s in line.split("|")[1:-1]]
        if (
            len(columns) != 4
            or columns[0] != "lookup"
            or not columns[1].endswith((".directory", ".descriptor_reg"))
        ):
            continue
        if not re.fullmatch(r"8192x(28|29|30|31|32)", columns[2]) or columns[3] not in (
            "LUT",
            "Block RAM",
        ):
            raise ValueError(("Unknown mapping", columns))
        rows.append(columns[1:])
    if len(rows) != n or len({r[-1] for r in rows}) != 1:
        raise ValueError(("Inconsistent read ports", folder, rows))
    return {"method": rows[0][-1], "synthesis_log": sha(report), "rom": rows}


def publish():
    archive = read(DATA / "shift-rtl.json")
    reference = read(DATA / "shape-rtl.json")
    rows = []
    docs = []
    original_mapping = []
    for n, s in CASES:
        for mode in MODES:
            src = control(mode, n, s)
            orig = read(src / "source.json")
            base = ports.checked(src, orig)
            target = FOLDER / src.parent.name / mode
            doc = read(target / "source.json")
            test = ports.checked(target, doc)
            other = archive if mode in shift.METHODS else reference
            if (
                test != read(target / "summary.json")
                or base not in other["cases"]
                or doc["control"] != sha(src / "summary.json")
                or doc["document"] != sha(DOC)
                or any(
                    test[k] != base[k]
                    for k in (
                        "qdr",
                        "ports",
                        "ports_per_copy",
                        "sites",
                        "vectors",
                        "cycles",
                        "valid",
                        "sweep_responses",
                        "core_cycles",
                        "period_ns",
                        "storage",
                    )
                )
                or {k for k in orig["files"] if doc["files"].get(k) != orig["files"][k]}
                != {"lane.svh", "memories.svh"}
            ):
                raise ValueError("Original and fixed inputs differ")
            count = fixed_copies(target / "mapped.v", n, s)
            info = mapping(src, n)
            original_mapping.append(info)
            fields = ("bram_equiv", "lut", "ff", "setup_ns", "hold_ns", "met")
            rows.append(
                {
                    "ports": n,
                    "ports_per_copy": s,
                    "bytes": test["storage"],
                    "directory_bram36": count,
                    "control_directory": info["method"],
                    "valid": test["valid"],
                    **subtotal(test),
                    **{"control_" + k: base[k] for k in fields},
                    **{"delta_" + k: test[k] - base[k] for k in fields[:3]},
                }
            )
            docs.append(test)
    save_table(DATA / "matched.csv", rows)
    write(
        DATA / "matched.json",
        {
            "cases": docs,
            "original_mapping": original_mapping,
            "document": sha(DOC),
            "control": sha(DATA / "shift-rtl.json"),
            "code": sha(Path(__file__)),
            "summary": sha(DATA / "matched.csv"),
        },
    )
    print("Matched descriptors", len(rows), sum(r["met"] for r in rows), "met timing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("11", "22", "42"))
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--inputs", action="store_true")
    p.add_argument("--rtl", action="store_true")
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if not args.publish:
        for n, s in CASES:
            if args.case and f"{n}{s}" != args.case:
                continue
            for mode in MODES:
                if args.mode and args.mode != mode:
                    continue
                target, doc = prepare(mode, n, s)
                if not args.inputs:
                    ports.execute(target, doc, args.rtl)
                    if not args.rtl:
                        print(
                            "Matched blocks",
                            fixed_copies(target / "mapped.v", n, s),
                            flush=True,
                        )
    if args.publish or not (args.case or args.mode or args.rtl or args.inputs):
        publish()


if __name__ == "__main__":
    main()
