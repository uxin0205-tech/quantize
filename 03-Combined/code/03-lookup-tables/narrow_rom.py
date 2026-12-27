"""Test optional fixed-field packing independently of the selected 145,443 B ROM."""

import hashlib
import math
import shutil
from pathlib import Path

from adaptive import stream_decode as stream
from final06.protocol import read, sha, write

from .control import OUT
from .hardware.prepare import ROM, data
from .narrow_read import value, verify
from .share import DATA, save_table

TRIAL = OUT / "storage/narrow"
QMS = ROM.parent / "06-s16/models/balanced.qms"
FIELDS = {
    "cached_scale_codes": ("_u8", "|i1", "biased8"),
    "cached_bias_x": ("_raw", "|i1", "int8"),
    "cached_bias_y": ("_raw", "|i1", "int8"),
    "endpoint_table": ("_u16", "<i2", "biased16"),
}


def fixed_fields():
    """Use actual serialized integer fields, without re-quantization or clipping."""
    archive = stream.recover(QMS.read_bytes())
    header = stream.header_of(archive["index.json"])
    if header["model"] != "s16":
        raise ValueError("Wrong parent")
    fields = {}
    data = archive["weights.bin"]
    offset = 0
    arrays = {}
    for key, dtype, shape in header["arrays"]:
        if dtype not in ("|i1", "<i2") or key in arrays:
            raise ValueError("Unexpected field")
        count = math.prod(shape)
        end = offset + count * int(dtype[-1])
        arrays[key] = (dtype, count, data[offset:end])
        offset = end
    if offset != len(data):
        raise ValueError("Unexpected tensor body")
    for t in read(ROM / "layout.json")["s16"]["tables"]:
        if t["raw_bytes"] != 4 * t["count"]:
            continue
        name = t["name"]
        (e,) = [e for e in header["entries"] if e["name"] == "graph.model." + name]
        suffix, expected, kind = FIELDS[name.split(".")[-1]]
        dt, count, raw = arrays[e["key"] + suffix]
        if dt != expected or count != t["count"] or math.prod(e["shape"]) != count:
            raise ValueError("Incompatible QMS array " + name)
        fields[name] = kind, raw
    if len(fields) != 8:
        raise ValueError("Expected eight fixed YOLO tables")
    return fields


def check_bounds(blob, table):
    for index in (-1, table["count"]):
        try:
            value(blob, table, index)
        except IndexError:
            continue
        raise AssertionError("Accepted an out-of-range ROM address")


def build():
    TRIAL.mkdir(parents=True, exist_ok=True)
    original = read(ROM / "layout.json")
    tables = data()  # Independently verify and restore the original ROM.
    expected = {(model, t["name"]): y for model, t, _, y, _ in tables}
    fields = fixed_fields()
    rows, layout, results = [], {}, {}
    for model in ("s16", "m04"):
        info = original[model]
        blob = (ROM / (model + "-delta.bin")).read_bytes()
        packed = bytearray()
        entries = []
        for t in info["tables"]:
            name, start, count = t["name"], t["offset"], t["count"]
            part = blob[start : start + t["bytes"]]
            encoding = "int16"
            change = model == "s16" and name in fields
            if change:
                if t["header"] or len(part) != 4 * count:
                    raise ValueError("Unexpected fixed array geometry")
                encoding, part = fields[name]
            elif t["header"]:
                encoding = "base_delta" if t["shift"] else "header16"
            elif len(part) != 2 * count:
                raise ValueError("Unexpected literal width")
            new = dict(t, offset=len(packed), bytes=len(part), encoding=encoding)
            entries.append(new)
            packed.extend(part)
            rows.append(
                {
                    "model": model,
                    "name": name,
                    "count": count,
                    "encoding": encoding,
                    "expanded": t["raw_bytes"],
                    "literal_narrow": len(part) if change else t["raw_bytes"],
                    "selected": t["bytes"],
                    "optional": len(part),
                    "extra_saving": t["bytes"] - len(part),
                    "source_sha256": t["raw_sha256"],
                    "payload_sha256": hashlib.sha256(part).hexdigest(),
                }
            )
        target = TRIAL / (model + "-narrow.bin")
        target.write_bytes(packed)
        spec = layout[model] = dict(info, tables=entries, sha256=sha(target))
        count = verify(packed, spec)
        for t in entries:
            oracle = expected.pop((model, t["name"]))
            check_bounds(packed, t)
            for i, y in enumerate(oracle):
                if value(packed, t, i) != y:
                    raise ValueError(("Mismatch", model, t["name"], i))
        results[model] = dict(
            entries=count,
            tables=len(entries),
            **{
                k: sum(r[k] for r in rows if r["model"] == model)
                for k in (
                    "expanded",
                    "literal_narrow",
                    "selected",
                    "optional",
                    "extra_saving",
                )
            },
        )
    total = {k: sum(r[k] for r in results.values()) for k in results["s16"]}
    if (
        expected
        or total["entries"] != 105143
        or total["selected"] != 145443
        or total["optional"] != 142287
    ):
        raise ValueError(("Coverage or size mismatch", total))
    write(TRIAL / "layout.json", layout)
    shutil.copyfile(Path(__file__).with_name("narrow_read.py"), TRIAL / "read.py")
    save_table(DATA / "rom-widths.csv", rows)
    checks = {
        "models": results,
        "total": total,
        "qms_sha256": sha(QMS),
        "selected_sha256": {k: s["sha256"] for k, s in original.items()},
        "optional_sha256": {k: s["sha256"] for k, s in layout.items()},
        "raw_sha256": {k: s["raw_sha256"] for k, s in layout.items()},
        "exact_entries": total["entries"],
        "rejected_addresses": len(rows) * 2,
    }
    write(DATA / "rom-widths.json", checks)
    print(results, total, flush=True)


if __name__ == "__main__":
    build()
