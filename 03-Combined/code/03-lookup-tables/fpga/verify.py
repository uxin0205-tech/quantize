"""Match rendered area and timing rows to the published functional test receipts."""

import csv
import hashlib
import json


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate(folder, sources, groups):
    def read(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    def table(name):
        with (folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def sha(name):
        return digest((folder / (name + ".json")).read_bytes())

    matched = ((1, 1), (2, 2), (4, 2))
    layout = ((1, 1), (2, 1), (2, 2), (4, 1), (4, 2))
    original = ("literal", "delta_pool")
    shared = ("literal", "global", "global_xy")
    moved = ("shift", "shift_xy")
    crossed = ("global", "shift", "global_xy", "shift_xy")
    stages = ("ports", "width", "shape-rtl", "shift-rtl", "matched")
    if tuple(groups) != stages[: len(groups)]:
        raise ValueError("Incomplete circuit sequence")
    hw = "study27/hardware/"
    memory = read("memory-ports")
    if (
        memory["source"] != sha("ports")
        or memory["script"] != sources[hw + "memory_ports.py"]
        or memory["table"] != digest((folder / "memory-ports.csv").read_bytes())
        or memory["cases"] != 10
    ):
        raise ValueError("Different netlist analysis")
    blocks = {}
    for row in table("memory-ports"):
        n, s, b, w, u, c = (
            int(row[k])
            for k in (
                "ports",
                "ports_per_copy",
                "size_kbit",
                "read_width_a",
                "read_width_b",
                "blocks",
            )
        )
        if w <= 0 or (u > 0) != (n > 1) or c <= 0 or b not in (18, 36):
            raise ValueError("Unverified RAM instance")
        key = (n, s, row["mode"], b)
        blocks[key] = blocks.get(key, 0) + c
    vectors = {}
    measured = {}
    raw = read("rom-widths")
    qdr = {r["mode"]: r for r in table("shapes") if r["width"] == "16"}
    qds = {r["mode"]: r for r in table("shift")}
    for section, methods in zip(
        stages, (original, original, shared, moved, crossed), strict=True
    ):
        if section not in groups:
            break
        rec = read(section)
        if section == "ports" and rec["design"] != sources[hw + "PORTS.md"]:
            raise ValueError("Multiport design changed")
        if section == "shape-rtl" and (
            rec["control"] != sha("width")
            or rec["layout"] != sha("shapes")
            or rec["source"] != sources[hw + "shape_lane.sv"]
        ):
            raise ValueError("Different block-sharing control")
        if section == "shift-rtl" and (
            rec["control"] != sha("shape-rtl")
            or rec["format"] != sha("shift")
            or rec["generator"] != sources[hw + "shift_rtl.py"]
            or rec["harness"] != sources[hw + "shape_rtl.py"]
            or rec["lane"] != sources[hw + "shape_lane.sv"]
            or rec["summary"] != digest((folder / "shift-rtl.csv").read_bytes())
        ):
            raise ValueError("Different shift control")
        setups = layout if section == "ports" else matched
        sequence = [(n, s, m) for n, s in setups for m in methods]
        if section == "matched":
            if (
                rec["control"] != sha("shift-rtl")
                or rec["document"] != sources[hw + "MATCHED.md"]
                or rec["code"] != sources[hw + "descriptor.py"]
                or rec["summary"] != digest((folder / "matched.csv").read_bytes())
            ):
                raise ValueError("Different fixed-directory inputs")
            origin = dict(zip(sequence, rec["original_mapping"], strict=True))
        for (n, s, m), x in zip(sequence, rec["cases"], strict=True):
            if section == "ports" and any(
                x[f"bram{b}"] != blocks.get((n, s, m, b), 0) for b in (18, 36)
            ):
                raise ValueError("Port counts differ from the core area")
            if (
                (x["ports"], x["ports_per_copy"], x["mode"]) != (n, s, m)
                or (x["core_cycles"], x["registered_cycles"], x["period_ns"])
                != (3, 5, 4)
                or x["sites"] != 105143
                or x["sweep_responses"] != n * 105143
                or x["valid"] < n * 105143
                or x["vectors"] != vectors.setdefault(n, x["vectors"])
                or x["bram_equiv"] != x["bram36"] + x["bram18"] / 2
                or x["met"] != (min(x["setup_ns"], x["hold_ns"]) >= 0)
                or not all(
                    len(x["hashes"][k]) == 64
                    for k in (
                        "rtl/result.log",
                        "post/result.log",
                        "timing.rpt",
                        "hierarchy.rpt",
                        "route.rpt",
                    )
                )
            ):
                raise ValueError(("Unmatched verification or timing", section, n, s, m))
            if section == "width":
                base = measured["ports", n, s, m]
                control = digest(
                    (json.dumps(base, ensure_ascii=False, indent=2) + "\n").encode()
                )
                if (
                    x["control"] != control
                    or x["yolo_rom"] != raw["optional_sha256"]["s16"]
                ):
                    raise ValueError("Incorrect small-ROM reference")
            if section in ("shape-rtl", "shift-rtl"):
                driver = qdr[m] if section == "shape-rtl" else qds[m]
                size = int(driver.get("total_bytes") or driver["bytes"])
                if x["qdr"] != driver["sha256"] or x["storage"] != size:
                    raise ValueError("Implementation did not use the reported archive")
            if section == "matched":
                prev = "shape-rtl" if m in shared else "shift-rtl"
                base = measured[prev, n, s, m]
                log = origin[n, s, m]
                control = digest(
                    (json.dumps(base, ensure_ascii=False, indent=2) + "\n").encode()
                )
                if (
                    x["control"] != control
                    or x["document"] != rec["document"]
                    or x["bram36"] < 8 * n // s
                    or any(
                        x[k] != base[k] for k in ("qdr", "storage", "cycles", "valid")
                    )
                    or log["method"] not in ("LUT", "Block RAM")
                    or len(log["synthesis_log"]) != 64
                    or len(log["rom"]) != n
                    or any(r[-1] != log["method"] for r in log["rom"])
                ):
                    raise ValueError("Directory control is not the same circuit")
            measured[section, n, s, m] = x
        if section == "shape-rtl":
            comparable = [("width", m, "narrow_" + m) for m in original] + [
                (section, m, "shared_" + m) for m in shared
            ]
        elif section == "shift-rtl":
            comparable = [
                ("shape-rtl" if m in shared else section, m, m) for m in crossed
            ]
        elif section == "matched":
            comparable = [(section, m, None) for m in crossed]
        else:
            comparable = [(section, m, None) for m in original]
        expected = [(n, s, *cfg) for n, s in setups for cfg in comparable]
        for (n, s, kind, mode, title), row in zip(
            expected, table(section), strict=True
        ):
            x = dict(measured[kind, n, s, mode])
            x["design"] = title
            x["bytes"] = x.get("storage")
            if section == "ports":
                c = measured["ports", n, s, "literal"]
                x.update(
                    saved_bram=c["bram_equiv"] - x["bram_equiv"],
                    extra_lut=x["lut"] - c["lut"],
                    extra_ff=x["ff"] - c["ff"],
                )
            if section == "width":
                c = measured["ports", n, s, mode]
                x.update({"control_" + k: v for k, v in c.items()})
                x.update(
                    {"change_" + k: x[k] - c[k] for k in ("bram_equiv", "lut", "ff")}
                )
            if section == "matched":
                prev = "shape-rtl" if mode in shared else "shift-rtl"
                c = measured[prev, n, s, mode]
                x.update(
                    directory_bram36=8 * n // s,
                    control_directory=origin[n, s, mode]["method"],
                )
                x.update({"control_" + k: v for k, v in c.items()})
                x.update(
                    {"delta_" + k: x[k] - c[k] for k in ("bram_equiv", "lut", "ff")}
                )
            if any(str(x[k]) != v for k, v in row.items()):
                raise ValueError(("Inconsistent resource table", section, n, s, mode))
    print(f"已比對 {len(measured)} 份電路紀錄與表格，共用的對照只計一次。")
