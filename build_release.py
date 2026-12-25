"""Write a standalone integer archive and verify every byte and every unpacked coefficient."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bitstorage import decode_groups, encode_groups, load_fields
from integer_ops import Origin


def obsolete(tag, name):
    if tag == "m04":
        return name.endswith((".A_logs", "._gelu_residual_nodes"))
    return name.endswith(
        (
            ".anchors",
            ".strides",
            ".proxy.knots",
            ".proxy.values",
            ".reciprocal.table",
            ".affine.coefficients",
            ".affine.table_x",
            ".affine.table_y",
        )
    )


def check_json(value):
    if isinstance(value, dict):
        for v in value.values():
            check_json(v)
    elif isinstance(value, list):
        for v in value:
            check_json(v)
    elif type(value) not in (int, bool, str):
        raise ValueError("Noninteger deployment field")


def transfer(src, folder, tag):
    origin = Origin(src, tag)
    source = json.loads((src / "index.json").read_text())
    arrays, index, counts = {}, [], Counter()
    if origin.rom is not None:
        arrays["e1_packed"] = origin.rom
    for e in source["entries"]:
        name = e["name"]
        if obsolete(tag, name):
            continue
        fields, shape = origin.raw[name]
        coded = encode_groups(fields)
        restored = decode_groups(coded, math.prod(shape))
        for key in set(fields) | set(restored):
            if key != "bits" and not np.array_equal(fields[key], restored[key]):
                raise ValueError((name, key))
        arrays.update({e["key"] + "_" + suffix: v for suffix, v in coded.items()})
        index.append(e)
        if e["kind"] == "parameter":
            width = fields["grid"].shape[1]
            if "bits" in fields:
                for b, count in zip(*np.unique(fields["bits"], return_counts=True)):
                    counts[int(b)] += int(count) * width
            else:
                counts[8] += math.prod(shape)
    if any(v.dtype not in (np.int8, np.int16) for v in arrays.values()):
        raise ValueError("Invalid binary dtype")
    blob = b"".join(v.tobytes() for v in arrays.values())
    (folder / "weights.bin").write_bytes(blob)
    header = dict(
        source,
        entries=index,
        packing="group_v1",
        payload_sha256=hashlib.sha256(blob).hexdigest(),
        arrays=[[k, v.dtype.str, list(v.shape)] for k, v in arrays.items()],
    )
    if tag == "m04":
        aux = src.parent / "tables"
        with np.load(aux / "tables.npz", allow_pickle=False) as tables:
            if any(table.dtype != np.int16 for table in tables.values()):
                raise TypeError("Noninteger operator LUT")
        check_json(json.loads((aux / "sites.json").read_text()))
        header["table_checksums"] = {}
        for filename in ("tables.npz", "sites.json"):
            data = (aux / filename).read_bytes()
            header["table_checksums"][filename] = hashlib.sha256(data).hexdigest()
            (folder / filename).write_bytes(data)
    check_json(header)
    (folder / "index.json").write_text(json.dumps(header, separators=(",", ":")))
    readback = load_fields(folder, header)
    if set(readback) != set(arrays) or any(
        not np.array_equal(readback[k], v) for k, v in arrays.items()
    ):
        raise ValueError("Binary readback failed")
    rebuilt = Origin(folder, tag)
    for e in index:
        name = e["name"]
        f, shape = rebuilt.raw[name]
        if tuple(e["shape"]) != shape:
            raise ValueError(name)
        for attr, value in origin.raw[name][0].items():
            if attr != "bits" and not np.array_equal(value, f[attr]):
                raise ValueError((name, attr))
    return {
        "model": tag,
        "source": src.name,
        "parameter_histogram": counts,
        "mean_bits": sum(k * v for k, v in counts.items()) / sum(counts.values()),
        "payload_bytes": len(blob),
        "model_bytes": sum(p.stat().st_size for p in folder.iterdir()),
        "payload_sha256": header["payload_sha256"],
        "tensors": len(index),
        "skipped": sorted(set(origin.raw) - set(rebuilt.raw)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    p.add_argument("case")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    src = Path("runs") / args.tag / args.case
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp) / "output"
        folder.mkdir()
        result = transfer(src, folder, args.tag)
        if args.out.exists():
            raise FileExistsError(args.out)
        folder.rename(args.out)
    (src / "packing.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k not in ("skipped", "payload_sha256")})


if __name__ == "__main__":
    main()
