"""Isolate whether preserving the width of the eight packed YOLO arrays saves FPGA area."""

import argparse
import shutil
import struct

from final06.protocol import read, sha, write

from ..control import OUT
from ..narrow_read import verify
from ..share import DATA, save_table
from . import ports
from .latency import replace_exact
from .prepare import RESULT, hexword
from .summarize import subtotal

CASES = ((1, 1), (2, 2), (4, 2))
FOLDER = RESULT / "width"
VARIANT = OUT / "storage/narrow"


def convert(folder):
    desc = read(VARIANT / "layout.json")["s16"]
    narrow = (VARIANT / "s16-narrow.bin").read_bytes()
    if verify(narrow, desc) != 50220:
        raise ValueError("Incomplete YOLO ROM")
    lane = (folder / "lane.svh").read_text()
    memories = (folder / "memories.svh").read_text()
    sizes = []
    for i, t in enumerate(desc["tables"]):
        if t["raw_bytes"] == 2 * t["count"]:
            continue
        kind = t["encoding"]
        n = t["count"]
        key = f"bank{i}_r"
        path = folder / (key + ".mem")
        offset = t["offset"]
        width = 16 if kind == "biased16" else 8
        a = struct.unpack_from(f"<{n}" + ("H" if width == 16 else "B"), narrow, offset)
        if kind == "int8":
            expression = "{{24{" + key + "[7]}}," + key + "}"
            decoded = [v if v < 128 else v - 256 for v in a]
        elif kind in ("biased8", "biased16"):
            expression = (
                "{"
                + str(32 - width)
                + "'d0, ("
                + key
                + f" ^ {width}'h"
                + hexword(width, 1 << (width - 1))
                + ")}"
            )
            decoded = [v ^ (1 << (width - 1)) for v in a]
        else:
            raise ValueError(kind)
        expected = "".join(hexword(32, v) + "\n" for v in decoded)
        if path.read_text() != expected or width * n != 8 * t["bytes"]:
            raise ValueError("Changed logical values " + key)
        path.write_text("".join(hexword(width, v) + "\n" for v in a))
        memories = replace_exact(
            memories,
            "reg [31:0] " + key + "_rom",
            f"reg [{width - 1}:0] " + key + "_rom",
        )
        lane = replace_exact(
            lane, "reg [31:0] " + key + ";", f"reg [{width - 1}:0] " + key + ";"
        )
        lane = replace_exact(
            lane, "{" + key + ", 8'h00}", "{" + expression + ", 8'h00}"
        )
        sizes.append((n, t["bytes"]))
    if (
        len(sizes) != 8
        or sum(n for n, _ in sizes) != 1066
        or sum(b for _, b in sizes) != 1108
    ):
        raise ValueError("Incorrect fixed-field totals")
    (folder / "lane.svh").write_text(lane)
    (folder / "memories.svh").write_text(memories)


def prepare(mode, n, s):
    src = ports.FOLDER / f"n{n}s{s}" / mode
    target = FOLDER / f"n{n}s{s}" / mode
    target.mkdir(exist_ok=True, parents=True)
    original = read(src / "source.json")
    summary = read(src / "summary.json")
    if ports.checked(src, original) != summary:
        raise ValueError("Missing or inconsistent control")
    for name in original["files"]:
        shutil.copyfile(src / name, target / name)
    convert(target)
    doc = original | {
        "control": sha(src / "summary.json"),
        "yolo_rom": sha(VARIANT / "s16-narrow.bin"),
        "files": {name: sha(target / name) for name in original["files"]},
    }
    if (target / "summary.json").exists() and read(target / "source.json") != doc:
        raise ValueError("Design changed since the previous evaluation")
    write(target / "source.json", doc)
    return target, doc


def publish():
    docs = []
    rows = []
    sizes = read(DATA / "rom-widths.json")
    for n, s in CASES:
        for mode in ports.MODES:
            p = FOLDER / f"n{n}s{s}" / mode
            control = ports.FOLDER / f"n{n}s{s}" / mode
            base = read(control / "summary.json")
            r = ports.checked(p, read(p / "source.json"))
            if (
                r != read(p / "summary.json")
                or r["control"] != sha(control / "summary.json")
                or base != ports.checked(control, read(control / "source.json"))
                or r["yolo_rom"] != sizes["optional_sha256"]["s16"]
                or any(
                    r[k] != base[k]
                    for k in (
                        "vectors",
                        "valid",
                        "sites",
                        "sweep_responses",
                        "mode",
                        "ports",
                        "ports_per_copy",
                    )
                )
            ):
                raise ValueError("Unmatched width comparison")
            docs.append(r)
            rows.append(
                {
                    "ports": n,
                    "ports_per_copy": s,
                    **subtotal(r),
                    **{
                        "control_" + k: base[k]
                        for k in (
                            "bram_equiv",
                            "lut",
                            "ff",
                            "met",
                            "setup_ns",
                            "hold_ns",
                        )
                    },
                    **{
                        "change_" + k: r[k] - base[k]
                        for k in ("bram_equiv", "lut", "ff")
                    },
                }
            )
    write(DATA / "width.json", {"cases": docs})
    save_table(DATA / "width.csv", rows)
    print(
        "Verified",
        len(rows),
        "width comparisons,",
        sum(r["met"] for r in rows),
        "met timing",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--rtl", action="store_true")
    p.add_argument("--case", choices=("11", "22", "42"))
    opt = p.parse_args()
    if not opt.publish:
        for n, s in CASES:
            if opt.case and opt.case != f"{n}{s}":
                continue
            for mode in ports.MODES:
                folder, doc = prepare(mode, n, s)
                ports.execute(folder, doc, opt.rtl)
    if not opt.rtl and not opt.case:
        publish()


if __name__ == "__main__":
    main()
