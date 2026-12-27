"""Matched 2, 3 and 4 cycle designs with internal drivers and no pin delay LUTs."""

import argparse
import os
import shutil

from final06.protocol import read, sha, write

from .clocked import call, simulate
from .evidence import clock_check
from .prepare import MODES, RESULT, SOURCE

CUTS = {"p4": (1, 1), "p3g": (1, 0), "p3m": (0, 1), "p2": (0, 0)}
EXP = RESULT / "pipeline"


def count_valid(reference, n):
    q = [0] * n
    total = 0
    for line in (reference / "vectors.mem").read_text().splitlines():
        v = int(line, 16)
        if v >> 55:
            q = [0] * n
        total += q.pop(0)
        q.append((v >> 32) & 1)
    return total


def replace_exact(text, a, b, n=1):
    if text.count(a) != n:
        raise ValueError(("Unexpected simulation template", a, text.count(a)))
    return text.replace(a, b)


def inputs(mode, cut):
    g, m = CUTS[cut]
    n = 2 + g + m
    top = (SOURCE / "clocked.sv").read_text()
    for a, b in (
        ("reg [4:0] expected", f"reg [{n}:0] expected"),
        ("expected[3:0]", f"expected[{n - 1}:0]"),
        ("expected[4]", f"expected[{n}]"),
    ):
        top = replace_exact(top, a, b)
    tb = (SOURCE / "tb.sv").read_text()
    for a, b, count in (
        ("expect_q [0:4]", f"expect_q [0:{n}]", 1),
        ("k<=4", f"k<={n}", 2),
        ("k=4;k>0", f"k={n};k>0", 1),
        ("expect_q[4]", f"expect_q[{n}]", 4),
        ("latency=4", f"latency={n}", 1),
    ):
        tb = replace_exact(tb, a, b, count)
    reference = RESULT / mode
    folder = EXP / cut / mode
    folder.mkdir(exist_ok=True, parents=True)
    state = read(reference / "design.json")
    receipt = read(reference / "clocked/summary.json")
    if not receipt["met"] or sha(reference / "vectors.mem") != state["test"]["sha256"]:
        raise ValueError("Need the verified four-stage benchmark")
    x = read(reference / "clocked/source.json")
    for name, digest in x.items():
        if name in ("wrapper.sv", "clocked.sv"):
            continue
        f = reference / "clocked" / name
        if sha(f) != digest:
            raise ValueError(f)
        shutil.copyfile(f, folder / name)
    shutil.copyfile(SOURCE / "pipeline.sv", folder / "wrapper.sv")
    shutil.copyfile(reference / "vectors.mem", folder / "vectors.mem")
    (folder / "clocked.sv").write_text(top)
    (folder / "tb.sv").write_text(tb)
    valid = count_valid(reference, n)
    (folder / "size.svh").write_text(
        replace_exact(
            (reference / "size.svh").read_text(),
            "VALID " + str(state["test"]["valid"]),
            "VALID " + str(valid),
        )
    )
    (folder / "cuts.svh").write_text(f"localparam REG_G=1'b{g},REG_M=1'b{m};\n")
    doc = {
        "mode": mode,
        "cut": cut,
        "latency": n,
        "group_reg": g,
        "merge_reg": m,
        "valid": valid,
        "cycles": state["test"]["cycles"],
        "continuous": state["test"]["unique"],
        "inputs": {
            f.name: sha(f)
            for f in sorted(folder.iterdir())
            if f.suffix in (".sv", ".svh", ".xdc", ".tcl", ".mem")
        },
    }
    write(folder / "source.json", doc)
    return folder, doc


def exhaustive(p):
    folder = p / "all-addresses"
    folder.mkdir(exist_ok=True)
    for src in [*p.glob("*.mem"), *p.glob("*.svh")]:
        shutil.copyfile(src, folder / src.name)
    call(folder, folder / "compile.log", ["xvlog", "--sv", "../wrapper.sv", "../tb.sv"])
    call(
        folder,
        folder / "glbl.log",
        ["xvlog", os.environ["XILINX_VIVADO"] + "/data/verilog/src/glbl.v"],
    )
    call(
        folder,
        folder / "elab.log",
        [
            "xelab",
            "--mt",
            "2",
            "-L",
            "unisims_ver",
            "-L",
            "unimacro_ver",
            "-L",
            "secureip",
            "tb",
            "glbl",
            "-s",
            "test",
        ],
    )
    call(folder, folder / "result.log", ["xsim", "test", "-runall"])


def check_vectors(p, doc):
    text = (p / "all-addresses/result.log").read_text()
    result = "ROM_OK cycles={cycles} valid={valid} continuous={continuous} latency={latency}".format(
        **doc
    )
    if text.count(result) != 1 or "MISMATCH" in text or "ERROR:" in text:
        raise ValueError((p, result, text[-650:]))


def checked(p, doc):
    check_vectors(p, doc)
    r = clock_check(p)
    ref = next(x for x in read(RESULT / "results.json") if x["mode"] == doc["mode"])
    if any(r[k] != ref[k] for k in ("bram_equiv", "uram", "dsp")):
        raise ValueError("Different memory or multiplier inference")
    if any(sha(p / v) != h for v, h in doc["inputs"].items()):
        raise ValueError("Unexpected input changes")
    files = (
        "source.json",
        "all-addresses/result.log",
        "rtl/result.log",
        "post/result.log",
        "mapped.v",
        "clocks.tsv",
        "hierarchy.rpt",
        "timing.rpt",
        "route.rpt",
        "drc.rpt",
        "constraints.rpt",
    )
    return {
        **{k: v for k, v in doc.items() if k != "inputs"},
        **r,
        "hashes": {f: sha(p / f) for f in files},
    }


def run(mode, cut):
    p, doc = inputs(mode, cut)
    if not (p / "summary.json").is_file():
        print("Start", mode, cut, doc["latency"], flush=True)
        exhaustive(p)
        check_vectors(p, doc)
        simulate(p, "rtl")
        call(
            p,
            p / "run.log",
            [
                "vivado",
                "-mode",
                "batch",
                "-notrace",
                "-nojournal",
                "-nolog",
                "-source",
                "clocked.tcl",
            ],
        )
        simulate(p, "post")
    receipt = checked(p, doc)
    write(p / "summary.json", receipt)
    print(
        "Verified",
        cut,
        mode,
        *(
            receipt[k]
            for k in (
                "bram_equiv",
                "lut",
                "ff",
                "internal_setup_ns",
                "internal_hold_ns",
                "met",
            )
        ),
        flush=True,
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--cut", choices=CUTS)
    args = parser.parse_args()
    records = [
        run(mode, cut)
        for cut in ((args.cut,) if args.cut else CUTS)
        for mode in ((args.mode,) if args.mode else MODES)
    ]
    if len(records) == len(CUTS) * len(MODES):
        write(EXP / "results.json", records)


if __name__ == "__main__":
    main()
