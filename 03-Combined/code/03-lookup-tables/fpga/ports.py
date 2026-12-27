"""Matched port-count experiment with exhaustive, individual post-route comparisons."""

import argparse
import random
import re
import shutil

from final06.protocol import read, sha, write

from .clocked import call, simulate
from .evidence import clock_check
from .prepare import RESULT, SOURCE, data

MODES = ("literal", "delta_pool")
CASES = ((1, 1), (2, 1), (2, 2), (4, 1), (4, 2))
CUT = "p3g"
FOLDER = RESULT / "ports-walk"


def source_vectors(folder, rows, events, ports):
    """Build the internal driver independently of the reference response path."""

    def bounds(values):
        n = len(values)
        return n - 1, n // 3, (n // 3 - 1) % n

    cases = ["always_comb begin", "  case(id)"]
    for i, row in enumerate(rows[1:]):
        h, fwd, rev = bounds(row)
        cases.append(f"  5'd{i}: next_bounds={{16'd{h},16'd{fwd},16'd{rev}}};")
    cases.extend(["  default: next_bounds=0;", "  endcase", "end"])
    (folder / "next_bounds.svh").write_text("\n".join(cases) + "\n")
    suffix = events[sum(map(len, rows)) + 1 :]
    if not 1 < len(suffix) <= 8192:
        raise ValueError("Unsupported diagnostic suffix")
    digits = (22 * ports + 4) // 4
    (folder / "suffix.mem").write_text(
        "".join(f"{packed >> (33 * ports):0{digits}x}\n" for _, _, packed in suffix)
    )
    last, low, high = bounds(rows[0])
    return {"LAST0": last, "START0": low, "BACK0": high, "NTAIL": len(suffix)}


def vectors(folder, ports):
    rows = [r[3] for r in data()]
    n = sum(map(len, rows))
    rng = random.Random(1227)
    events = []
    verified = [set() for _ in range(ports)]

    def send(queries, reset=False, cover=False):
        if len(queries) != ports:
            raise ValueError("Missing read")
        requests = replies = 0
        hit_count = 0
        for p, (i, a, on) in enumerate(queries):
            hit = int(on and not reset and i < len(rows) and a < len(rows[i]))
            q = (on << 21) | (i << 16) | a
            y = (hit << 32) | ((rows[i][a] & 0xFFFFFFFF) if hit else 0)
            if cover:
                if not hit or (i, a) in verified[p]:
                    raise ValueError("Nonexhaustive per-port coverage")
                verified[p].add((i, a))
            hit_count += hit
            requests |= q << (22 * p)
            replies |= y << (33 * p)
        packed = (int(reset) << (55 * ports)) | (requests << (33 * ports)) | replies
        events.append((reset, hit_count, packed))

    idle = [(0, 0, 0)] * ports
    send(idle, True)
    # Every port visits every value exactly once, and every active port
    # requests from the very same table on every sweep cycle.
    for i, table in enumerate(rows):
        m = len(table)
        for a in range(m):
            qq = [a, m - 1 - a, (a + m // 3) % m, (m - 1 - a + m // 3) % m]
            send([(i, x, 1) for x in qq[:ports]], cover=True)
    if any(len(s) != n for s in verified):
        raise ValueError("Skipped index")
    for _ in range(8):
        send(idle)
    for i, table in enumerate(rows):
        for a in (0, 1, len(table) - 1, len(table), 65535):
            send([(i, a, 1)] * ports)
            send([(i, a, p % 2) for p in range(ports)])
    for t in range(25, 32):
        send([(t, 0, 1)] * ports)
    for t in range(4096):
        queries = []
        for p in range(ports):
            i = rng.randrange(len(rows))
            addr = rng.randrange(len(rows[i]))
            queries.append((i, addr, int((p + t) % 7 != 3)))
        send(queries, t % 509 == 0)
    for _ in range(8):
        send(idle)
    pending = [0] * 5
    replies = 0
    for reset, nvalid, _ in events:
        if reset:
            pending = [0] * 5
        replies += pending.pop(0)
        pending.append(nvalid)
    width = (55 * ports + 4) // 4
    path = folder / "vectors.mem"
    path.write_text("".join(f"{bits:0{width}x}\n" for _, _, bits in events))
    return {
        "driver": source_vectors(folder, rows, events, ports),
        "sites": n,
        "sweep_responses": n * ports,
        "valid": replies,
        "cycles": len(events),
        "vectors": sha(path),
    }


def prepare(mode, ports, share):
    if mode not in MODES or (ports, share) not in CASES:
        raise ValueError("Unsupported comparison")
    folder = FOLDER / f"n{ports}s{share}" / mode
    folder.mkdir(parents=True, exist_ok=True)
    src = RESULT / "pipeline" / CUT / mode
    original = read(src / "source.json")
    if original["latency"] != 3 or not read(src / "summary.json")["met"]:
        raise ValueError("Need the validated 3-cycle port")
    for f, digest in original["inputs"].items():
        if sha(src / f) != digest:
            raise ValueError("Source changed")
        if f.startswith("bank") and f.endswith(".mem") or f == "cuts.svh":
            shutil.copyfile(src / f, folder / f)
    # Only the array declarations and initialization move out of each
    # lane. All per-port address, endpoint, decode and reset logic is unchanged.
    body = (
        (src / "wrapper.sv").read_text().split(");\n", 1)[1].rsplit("endmodule", 1)[0]
    )
    body = body.replace("  generate\n", "").replace("  endgenerate\n", "")
    banks = (src / "banks.svh").read_text().splitlines(keepends=True)
    shared = [
        line
        for line in banks
        if line.startswith(("(* rom_style=", "initial $readmemh"))
    ]
    if len(shared) < 2 or len(shared) % 2 or "generate" in body:
        raise ValueError("Unexpected ROM code")
    (folder / "memories.svh").write_text("".join(shared))
    (folder / "lane.svh").write_text(
        body.replace(
            '`include "banks.svh"',
            "".join(line for line in banks if line not in shared),
        )
    )
    shutil.copyfile(SOURCE / "clocked.xdc", folder / "clocked.xdc")
    for a, b in (
        ("ports.sv", "wrapper.sv"),
        ("ports_io.sv", "clocked.sv"),
        ("ports_tb.sv", "clocked_tb.sv"),
        ("clocked.tcl", "clocked.tcl"),
    ):
        shutil.copyfile(SOURCE / a, folder / b)
    test = vectors(folder, ports)
    params = {
        **test.pop("driver"),
        "NPORT": ports,
        "SHARE": share,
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
        "ports": ports,
        "ports_per_copy": share,
        "core_cycles": 3,
        "registered_cycles": 5,
        **test,
        "source": sha(src / "source.json"),
        "files": {
            p.name: sha(p)
            for p in sorted(folder.iterdir())
            if p.suffix in (".sv", ".svh", ".mem", ".xdc", ".tcl")
        },
    }
    write(folder / "source.json", doc)
    return folder, doc


def checked(folder, doc):
    for f, h in doc["files"].items():
        if sha(folder / f) != h:
            raise ValueError("Modified circuit")
    obj = clock_check(folder)
    for stage in ("rtl", "post"):
        functional(folder, doc, stage)
    files = (
        "source.json",
        "mapped.v",
        "hierarchy.rpt",
        "route.rpt",
        "drc.rpt",
        "clocks.tsv",
        "timing.rpt",
        "constraints.rpt",
        "rtl/result.log",
        "post/result.log",
    )
    return (
        {k: v for k, v in doc.items() if k != "files"}
        | obj
        | {"hashes": {f: sha(folder / f) for f in files}}
    )


def functional(folder, doc, stage):
    log = (folder / stage / "result.log").read_text()
    good = re.findall(
        r"ROM_CLOCK_OK ports=(\d+) shared=(\d+) core=(\d+) valid=(\d+) continuous=(\d+)",
        log,
    )
    if (
        any(
            x in log
            for x in ("STIMULUS t=", "MISMATCH", "Fatal:", "CHECK FAILED", "ERROR:")
        )
        or len(good) != 1
        or tuple(map(int, good[0]))
        != (
            doc["ports"],
            doc["ports_per_copy"],
            3,
            doc["valid"],
            doc["sites"],
        )
    ):
        raise ValueError(("Inconsistent multiport response", folder, stage))


def run(mode, n, share, rtl=False):
    folder, doc = prepare(mode, n, share)
    return execute(folder, doc, rtl)


def execute(folder, doc, rtl=False):
    mode, n, share = doc["mode"], doc["ports"], doc["ports_per_copy"]
    if not (folder / "summary.json").is_file():
        print("Port test", n, share, mode, flush=True)
        simulate(folder, "rtl")
        functional(folder, doc, "rtl")
        if rtl:
            return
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
        simulate(folder, "post")
    result = checked(folder, doc)
    write(folder / "summary.json", result)
    print(
        mode,
        n,
        share,
        *(result[k] for k in ("bram_equiv", "lut", "ff", "setup_ns", "hold_ns", "met")),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("11", "21", "22", "41", "42"))
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--rtl", action="store_true")
    p.add_argument("--inputs", action="store_true")
    cfg = p.parse_args()
    records = []
    for n, share in CASES:
        if cfg.case and f"{n}{share}" != cfg.case:
            continue
        for mode in MODES:
            if cfg.mode and mode != cfg.mode:
                continue
            if cfg.inputs:
                print(prepare(mode, n, share)[0])
            else:
                records.append(run(mode, n, share, cfg.rtl))
    if len(records) == len(MODES) * len(CASES) and not cfg.rtl:
        write(FOLDER / "results.json", records)


if __name__ == "__main__":
    main()
