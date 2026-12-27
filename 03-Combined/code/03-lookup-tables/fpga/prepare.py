"""Derive equivalent memory banks and directed tests from the two actual ROMs."""

import argparse
import hashlib
import random
import shutil
import struct
from pathlib import Path

from final06.protocol import ROOT, read, sha, write
from research06.rom_read import unpack, verify

from ..control import OUT

SOURCE = Path(__file__).parent
ROM = ROOT / "deploy/06-delta/rom"
RESULT = OUT / "rtl"
MODES = ("literal", "delta_dist", "delta_block", "delta_pool")
INPUTS = ("wrapper.sv", "tb.sv", "lookup.xdc", "implement.tcl")


def data():
    tables = []
    desc = read(ROM / "layout.json")
    for key in ("s16", "m04"):
        spec = desc[key]
        blob = (ROM / (key + "-delta.bin")).read_bytes()
        verify(blob, spec)
        for rec in spec["tables"]:
            off, size, n = rec["offset"], rec["bytes"], rec["count"]
            raw, pair = unpack(blob[off : off + size], rec)
            width = 8 * len(raw) // n
            fmt = {16: "h", 32: "i"}[width]
            rows = struct.unpack(f"<{n}{fmt}", raw)
            tables.append((key, rec, width, rows, pair))
    if (
        len(tables) != 25
        or sum(t[1]["raw_bytes"] for t in tables) != 212418
        or sum(t[1]["bytes"] for t in tables) != 145443
    ):
        raise ValueError("Unexpected ROM geometry")
    return tables


def hexword(bits, v):
    return f"{v & ((1 << bits) - 1):0{bits // 4}x}"


def stimulus(rows, directory):
    rng = random.Random(1227)
    vectors = []
    pipeline = [0] * 4
    valid = 0

    def send(i, a, enabled=1, reset=0):
        nonlocal valid
        hit = int(bool(enabled and not reset and i < len(rows) and a < len(rows[i])))
        y = rows[i][a] if hit else 0
        req = (((reset * 2 + enabled) << 5) + i) << 16 | a
        vectors.append(hexword(56, (req << 33) | (hit << 32) | (y & 0xFFFFFFFF)))
        if reset:
            pipeline[:] = [0] * 4
        valid += pipeline.pop(0)
        pipeline.append(hit)

    send(0, 0, 0, 1)
    total = sum(map(len, rows))
    for i, values in enumerate(rows):
        for a in range(len(values)):
            send(i, a)
    for i, values in enumerate(rows):
        for a in (len(values), 65535, 0, len(values) - 1, 1):
            send(i, a)
            send(i, a, 0)
    for i in range(25, 32):
        send(i, 0)
    for t in range(4096):
        i = rng.randrange(len(rows))
        a = rng.randrange(len(rows[i]))
        send(i, a, t % 7 != 3, t % 509 == 0)
    for _ in range(6):
        send(0, 0, 0)
    (directory / "vectors.mem").write_text("\n".join(vectors) + "\n")
    (directory / "size.svh").write_text(
        f"`define ROWS {len(vectors)}\n`define VALID {valid}\n`define TOTAL {total}\n"
    )
    return {
        "cycles": len(vectors),
        "valid": valid,
        "unique": total,
        "latency": 4,
        "sha256": sha(directory / "vectors.mem"),
    }


def pooled_bases(tables, directory, lines):
    """Align decreasing power-of-two segments so address formation only needs a mux."""
    segments = {}
    for i, (_, t, _, values, pair) in enumerate(tables):
        if pair is None or len(set(values)) == 1:
            continue
        n = len(values) - 1
        shift = t["shift"]
        depth = n >> shift
        if depth < 2 or n & (n - 1):
            raise ValueError("Incompatible table for shared bank")
        segments[i] = pair[0][:depth]
    data, cases = [], []
    for i in sorted(segments, key=lambda index: -len(segments[index])):
        arr = segments[i]
        if len(data) % len(arr):
            raise ValueError("Misaligned segment")
        lo = tables[i][1]["shift"]
        hi = lo + len(arr).bit_length() - 2
        cases.append(
            f"  5'd{i}: base_a = 12'd{len(data)} | (12'd{len(arr) - 1} & (addr >> {lo})); // addr[{hi}:{lo}]"
        )
        data.extend(arr)
    if len(data) != 3328:
        raise ValueError("Changed base layout")
    (directory / "bank_pool.mem").write_text(
        "".join(hexword(16, x) + "\n" for x in data)
    )
    lines.extend(
        [
            '(* rom_style="block" *) reg [15:0] all_bases [0:3327];',
            'initial $readmemh("bank_pool.mem", all_bases);',
            "reg [11:0] base_a;",
            "reg [15:0] pooled;",
            "always @* begin",
            "  case(id)",
            *cases,
            "  default: base_a=0;",
            "  endcase",
            "end",
            "always @(posedge clk) pooled <= all_bases[base_a];",
        ]
    )
    return segments


def generate(mode, directory):
    tables = data()
    directory.mkdir(exist_ok=True, parents=True)
    for f in INPUTS:
        shutil.copyfile(SOURCE / f, directory / f)
    banks = []
    records = []
    pool = pooled_bases(tables, directory, banks) if mode == "delta_pool" else {}
    for i, (model, t, width, values, pair) in enumerate(tables):
        n = len(values)
        use = mode != "literal" and pair is not None
        # Identical endpoint elision for all tables of length 2^k + 1.
        last = n > 2 and (n - 1) & (n - 2) == 0
        count = n - int(last)
        banks.append(f"// {i} {model} {t['name']}")

        def bank(tag, style, bits, arr, shift=0, i=i):
            key = f"bank{i}_{tag}"
            if len(set(arr)) == 1:
                banks.append(
                    f"wire [{bits - 1}:0] {key} = {bits}'h{hexword(bits, arr[0])};"
                )
                return key
            path = directory / (key + ".mem")
            path.write_text("".join(hexword(bits, x) + "\n" for x in arr))
            msb = (len(arr) - 1).bit_length() + shift - 1
            banks.extend(
                [
                    f'(* rom_style="{style}" *) reg [{bits - 1}:0] {key}_rom [0:{len(arr) - 1}];',
                    f'initial $readmemh("{path.name}", {key}_rom);',
                    f"reg [{bits - 1}:0] {key};",
                    f"always @(posedge clk) if (id==5'd{i}) {key} <= {key}_rom[addr[{msb}:{shift}]];",
                ]
            )
            return key

        if use:
            base, delta = pair
            shift = t["shift"]
            assert width == 16 and last
            u = (
                "pooled"
                if i in pool
                else bank(
                    "b",
                    "distributed" if mode == "delta_dist" else "block",
                    16,
                    base[: ((count - 1) >> shift) + 1],
                    shift,
                )
            )
            d = bank("d", "block", 8, delta[:count])
        else:
            u = bank(
                "r", "block" if count >= 4096 else "distributed", width, values[:count]
            )
            d = "8'h00"
        banks.append(
            f"always @(posedge clk) hit[{i}] <= !rst && start && id==5'd{i} && addr<16'd{n};"
        )
        a = u if width == 32 else "{{16{" + u + "[15]}}," + u + "}"
        body = "{" + a + ", " + d + "}"
        if last:
            banks.append(
                f"reg tail{i};\nalways @(posedge clk) tail{i} <= (addr==16'd{count});"
            )
            body = f"tail{i} ? 40'h{hexword(40, values[-1] << 8)} : " + body
        banks.append(f"assign word_in[{i}] = {body};")
        records.append(
            {
                "id": i,
                "domain": model,
                "table": t["name"],
                "values": n,
                "width": width,
                "delta": use,
                "endpoint": last,
                "constant": len(set(values)) == 1,
                "sha256": t["raw_sha256"],
            }
        )
    text = "\n".join(banks) + "\n"
    (directory / "banks.svh").write_text(text)
    stimulus_info = stimulus([r[3] for r in tables], directory)
    report = {
        "mode": mode,
        "layout": sha(ROM / "layout.json"),
        "tables": records,
        "test": stimulus_info,
        "files": {k: sha(directory / k) for k in (*INPUTS, "banks.svh", "size.svh")},
        "banks": hashlib.sha256(
            "".join(sha(f) for f in sorted(directory.glob("bank*.mem"))).encode()
        ).hexdigest(),
    }
    write(directory / "design.json", report)
    print(mode, stimulus_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    generate(args.mode, RESULT / args.mode)
