"""Check registered OOC timing with an explicit external BUFG location and a full ROM walk."""

import argparse
import csv
import os
import shutil
import subprocess

from final06.protocol import read, sha, write

from .prepare import MODES, RESULT, SOURCE, data
from .report import find, row


def prepare(mode):
    folder = RESULT / mode
    baseline = next(i for i in read(RESULT / "results.json") if i["mode"] == mode)
    if any(baseline[k] != v for k, v in row(mode).items()):
        raise ValueError("Original OOC evidence changed")
    p = folder / "clocked"
    p.mkdir(exist_ok=True)
    for name in ("clocked.sv", "clocked_tb.sv", "clocked.xdc", "clocked.tcl"):
        shutil.copyfile(SOURCE / name, p / name)
    for f in [folder / "banks.svh", folder / "wrapper.sv", *folder.glob("bank*.mem")]:
        shutil.copyfile(f, p / f.name)
    words = []
    lines = ["always_comb begin", "  case (table_id)"]
    for i, entry in enumerate(data()):
        count = entry[1]["count"]
        lines.append(f"  5'd{i}: last = 16'd{count - 1};")
        words.extend(entry[3])
    lines.extend(["  default: last=0;", "  endcase", "end"])
    check = 0
    for v in words:
        check = ((check << 7 | check >> 25) ^ v) & 0xFFFFFFFF
    lines.extend(
        [
            f"localparam [16:0] TOTAL=17'd{len(words)};",
            f"localparam [31:0] REFERENCE=32'h{check:08x};",
        ]
    )
    (p / "walk.svh").write_text("\n".join(lines) + "\n")
    write(
        p / "source.json",
        {
            f.name: sha(f)
            for f in sorted(p.iterdir())
            if f.suffix in (".tcl", ".sv", ".svh", ".mem", ".xdc")
        },
    )
    return p


def call(work, path, args):
    with path.open("w") as out:
        proc = subprocess.run(
            args, stdout=out, stderr=subprocess.STDOUT, cwd=work, check=False
        )
    if proc.returncode or "ERROR:" in path.read_text():
        raise RuntimeError((args, path.read_text()[-1150:]))


def simulate(folder, kind):
    path = folder / kind
    path.mkdir(exist_ok=True)
    for src in [*folder.glob("*.mem"), *folder.glob("*.svh")]:
        shutil.copyfile(src, path / src.name)
    args = ["../wrapper.sv", "../clocked.sv"] if kind == "rtl" else ["../mapped.v"]
    call(path, path / "compile.log", ["xvlog", "--sv", *args, "../clocked_tb.sv"])
    if kind == "rtl":
        call(
            path,
            path / "glbl.log",
            ["xvlog", os.environ["XILINX_VIVADO"] + "/data/verilog/src/glbl.v"],
        )
    call(
        path,
        path / "elab.log",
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
            "clocked_tb",
            "glbl",
            "-s",
            "walk",
        ],
    )
    call(path, path / "result.log", ["xsim", "walk", "-runall"])
    log = (path / "result.log").read_text()
    if log.count("ROM_CLOCK_OK") != 1 or any(
        s in log
        for s in ("MISMATCH", "STIMULUS t=", "Fatal:", "CHECK FAILED", "ERROR:")
    ):
        raise ValueError((folder, kind, "internal ROM failed"))
    print(folder.parent.name, kind, "ROM_CLOCK_OK", flush=True)


def run(mode, phase):
    folder = prepare(mode)
    if phase in ("all", "rtl"):
        simulate(folder, "rtl")
    if phase in ("all", "build"):
        if "ROM_CLOCK_OK" not in (folder / "rtl/result.log").read_text():
            raise ValueError("Failed RTL")
        call(
            folder,
            folder / "run.log",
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
        route = find((folder / "run.log").read_text(), r"^(CLOCKED_ROUTE .*?)$")
        print(mode, route, flush=True)
    if phase in ("all", "post"):
        simulate(folder, "post")
        p = folder
        with (p / "clocks.tsv").open() as f:
            (timing,) = csv.DictReader(f, delimiter="\t")
        timing = {k: float(x) if k != "clock" else x for k, x in timing.items()}
        log = (p / "run.log").read_text()
        routes = (p / "route.rpt").read_text()
        if (
            any(
                s in log for s in ["CRITICAL WARNING:", "Route 35-197", "Timing 38-242"]
            )
            or timing["clock"] != "BUFGCE_X0Y86"
            or timing["period_ns"] != 4
        ):
            raise ValueError("Clock or implementation discrepancy")
        if int(find((p / "drc.rpt").read_text(), r"Checks found:\s*(\d+)")) or int(
            find(routes, r"# of nets with routing errors\.+\s*:\s*([0-9]+)")
        ):
            raise ValueError("Route or design rule error")
        timing["met"] = (
            "All user specified timing constraints are met."
            in (p / "timing.rpt").read_text()
        )
        evidence = (
            "source.json",
            "rtl/result.log",
            "post/result.log",
            "mapped.v",
            "clocks.tsv",
            "timing.rpt",
            "utilization.rpt",
            "constraints.rpt",
            "drc.rpt",
            "route.rpt",
        )
        write(
            p / "summary.json",
            {"mode": mode, **timing, "checksums": {f: sha(p / f) for f in evidence}},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["all", "rtl", "build", "post"])
    parser.add_argument("modes", nargs="+", choices=MODES)
    cfg = parser.parse_args()
    for m in cfg.modes:
        run(m, cfg.phase)
