"""Freeze selected integer artifacts and compare the GPU outputs to an independent unpacker."""

import argparse
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bitstorage import SD4, SD4_TAG, TABLE_TAG, load_fields
from build_release import check_json
from infer import IntegersOnly, digest, example, network
from region_layout import BITS, REGIONS, Factory, home, read, region, write


def reference_grid(fields, count):
    # Decode by reading little-endian pairs instead of expanding individual bits.
    codec = int(fields.pop("codec").item())
    bits = 4 if codec == SD4_TAG else codec
    alphabet = None
    if codec >= TABLE_TAG:
        bits = codec - TABLE_TAG
        alphabet = fields.pop("alphabet")
        if (
            bits not in range(3, 8)
            or alphabet.dtype != np.int8
            or alphabet.shape != (1 << bits,)
            or sorted(set(alphabet.tolist())) != alphabet.tolist()
            or -128 in alphabet
            or 0 not in alphabet
        ):
            raise ValueError("Invalid adaptive codebook")
    raw = fields.pop("stream").view(np.uint8)
    if raw.size != (count * bits + 7) // 8:
        raise ValueError("Stream length")
    pairs = np.empty(raw.size + 1, np.uint16)
    pairs[:-1], pairs[-1] = raw, 0
    pairs[:-1] |= pairs[1:] << 8
    result = np.empty(count, np.int8)
    mask = (1 << bits) - 1
    for start in range(0, count, 262144):
        offsets = np.arange(start, min(count, start + 262144), dtype=np.int32) * bits
        u = ((pairs[offsets // 8] >> (offsets % 8)) & mask).astype(np.int16)
        if alphabet is not None:
            q = alphabet[u]
        elif codec == SD4_TAG:
            q = np.array(SD4, np.int8)[u]
        else:
            q = np.where(u >= 1 << (bits - 1), u - (1 << bits), u)
        result[start : start + len(q)] = q
    return result.reshape(len(fields["mult"]), -1)


def reference_archive(factory, row, folder, raw):
    index = read(folder / "index.json")
    check_json(index)
    if (
        index["region_policy"] != row["policy"]
        or index["payload_sha256"] != row["payload_sha256"]
    ):
        raise ValueError("The model differs from the frozen selection")
    selected = factory.arrays(row["policy"])
    recovered = load_fields(folder, index)
    if selected.keys() != recovered.keys() or any(
        not np.array_equal(v, recovered[k]) for k, v in selected.items()
    ):
        raise ValueError("Changed integer fields")
    values = {}
    if "e1_packed" in selected:
        values["e1_packed"] = selected["e1_packed"]
    counters = dict.fromkeys(REGIONS[factory.tag], 0)
    for e in index["entries"]:
        prefix = e["key"] + "_"
        zone = region(factory.tag, e)
        source = factory.values["w8"]
        # Bias is replaced only where the corresponding layer was calibrated.
        owner = factory.zones.get(e["key"])
        if owner:
            bank = factory.values[row["policy"][owner]]
            if any(k.startswith(prefix) for k in bank):
                source = bank
        fields = {
            k[len(prefix) :]: v for k, v in source.items() if k.startswith(prefix)
        }
        if not fields or "levels" in fields:
            raise ValueError(e)
        if zone:
            count = math.prod(e["shape"])
            counters[zone] += count
            method = row["policy"][zone]
            if hasattr(factory, "expected_codec"):
                expected = factory.expected_codec(method, zone, fields)
            else:
                expected = SD4_TAG if method in ("lssd4", "sd4") else BITS[method]
            if (int(fields["codec"].item()) if "codec" in fields else 8) != expected:
                raise ValueError((e["name"], method))
            if "codec" in fields:
                fields["grid"] = reference_grid(fields, count)
        if "grid" in fields:
            fields["tail"] = np.empty(0, np.int16)
        values.update({prefix + k: v for k, v in fields.items()})
    if counters != factory.counts or sum(counters.values()) != row["matrix_count"]:
        raise ValueError("Region membership")
    if any(v.dtype not in (np.int8, np.int16) for v in values.values()):
        raise TypeError("Unexpected parameter type")
    raw.mkdir()
    for k in ("packing", "arrays", "payload_sha256"):
        index.pop(k)
    for name in index.get("table_checksums", {}):
        copyfile(folder / name, raw / name)
    if (raw / "tables.npz").exists():
        check_json(read(raw / "sites.json"))
        with np.load(raw / "tables.npz", allow_pickle=False) as tables:
            if any(v.dtype != np.int16 for v in tables.values()):
                raise ValueError("Expected integer tables")
    write(raw / "index.json", index)
    np.savez(raw / "parameters.npz", **values)


@torch.inference_mode()
def verify(factory, row, folder):
    tag = factory.tag
    with TemporaryDirectory(dir=folder.parent) as tmp:
        raw = Path(tmp) / "raw"
        reference_archive(factory, row, folder, raw)
        with IntegersOnly() as guard:
            label, net = network(folder)
            x = example(tag)
            y = net(x)
            torch.cuda.synchronize()
        label2, other = network(raw)
        ref = other(x)
        if label != tag or label2 != tag or net.unused or other.unused:
            raise ValueError("Unused tensors or wrong model")
        if y.keys() != ref.keys() or any(
            v.dtype not in (torch.int8, torch.int16)
            or v.dtype != ref[k].dtype
            or not torch.equal(v, ref[k])
            for k, v in y.items()
        ):
            raise ValueError("Packed integer replay failed")
        record = {
            "model": tag,
            "input_shape": list(x.shape),
            "output_sha256": digest(ref),
            "output_types": {k: str(v.dtype) for k, v in y.items()},
            "torch_ops": guard.ops,
            "torch_types": sorted(guard.types),
            "region_policy": row["policy"],
            "payload_sha256": row["payload_sha256"],
        }
        if tag == "m04":
            record["scan_saturations_updates"] = net.counts.tolist()
            if net.counts[:, 0].any() or not torch.equal(net.counts, other.counts):
                raise ValueError("Scan counters")
        fixture = folder / "fixture.json"
        if fixture.exists():
            if read(fixture) != record:
                raise ValueError("Fixture changed")
        else:
            write(fixture, record)
        print(
            "Verified",
            row["key"],
            row["model_bytes"],
            guard.ops,
            sorted(guard.types),
            flush=True,
        )


def main(tag):
    folder = home(tag)
    selection = read(folder / "selection.json")
    factory = Factory(tag)
    rows = {v["key"]: v for v in selection["chosen"].values()}
    for tier, name in selection["controls"].items():
        saved = read(folder / "dev" / (name + ".json"))
        if saved["matrix_mean_bits"] != selection["chosen"][tier]["matrix_mean_bits"]:
            raise ValueError("Unmatched reference bit width")
        rows.setdefault(name, {"key": name, **saved})
    for key, row in rows.items():
        if row != {"key": key, **read(folder / "dev" / (key + ".json"))}:
            raise ValueError("Development record changed")
        dest = folder / "packed" / key
        if not dest.exists():
            report = factory.materialize(row["policy"], dest)
            if any(row[k] != v for k, v in report.items()):
                raise ValueError("Export differs from development")
        if (
            sum(p.stat().st_size for p in dest.iterdir() if p.name != "fixture.json")
            != row["model_bytes"]
        ):
            raise ValueError("Different model size")
        verify(factory, row, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    main(p.parse_args().tag)
