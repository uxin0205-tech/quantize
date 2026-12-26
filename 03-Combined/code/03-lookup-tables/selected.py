"""Build one default S16 + M04 pair with lossless block deltas and the exact original QMS."""

import argparse
import importlib
import json
import struct
from pathlib import Path

import torch

from adaptive.resident_measure import standalone
from final06.protocol import PUB, ROOT, read, sha, write
from final06.runtime import members, stage, verify_tree

from .tables import MODEL, inputs
from .tables import ROOT as TABLES

DEST = ROOT / "deploy" / "06-delta"
SIZES = {"s16": 70837, "m04": 74606}


def create(tag):
    source = PUB / ("06-" + tag)
    verify_tree(source)
    profile = MODEL[tag]
    spec = read(source / "fixtures.json")
    row = spec["profiles"][profile]
    weight = row["weight"]
    digest = spec["files"][weight]
    audit = read(TABLES / (tag + ".json"))
    if digest != audit["qms"] or row["mode"] != "base":
        raise ValueError("Mismatched deployment reference")
    spec.update(
        default=profile, profiles={profile: row}, files={weight: digest}, modes={}
    )
    files = {f: (source / f).read_bytes() for f in members(source) if f.endswith(".py")}
    files["models/" + weight + ".qms"] = (
        source / "models" / (weight + ".qms")
    ).read_bytes()
    files["fixtures.json"] = json.dumps(spec, indent=2).encode()
    files["anchored_table.py"] = (ROOT / "final06/anchored_table.py").read_bytes()
    target = tag + "_integer.py"
    src = files[target].decode()
    if tag == "s16":
        old = "        self.logistic = sigmoid_table()"
        new = "        from anchored_table import compact\n        self.logistic = compact(sigmoid_table())"
    else:
        old = """        self.lut = {
            k: lut[v]
            for k, v in json.loads((folder / "sites.json").read_text()).items()
        }"""
        new = """        from anchored_table import compact
        sites = json.loads((folder / "sites.json").read_text())
        for key in {v for k,v in sites.items() if not k.startswith("order")}:
            lut[key] = compact(lut[key])
        self.lut = {k: lut[v] for k,v in sites.items()}"""
    if src.count(old) != 1:
        raise ValueError("Different runtime layout")
    files[target] = src.replace(old, new).encode()
    folder = DEST / ("06-" + tag)
    stage(folder, files)
    return folder


def image_bytes(net, tag, records):
    items = (
        {"logistic": net.logistic, "spline": net.spline, **net.tables}
        if tag == "s16"
        else {**net.lut, "scan_nodes": net.sp}
    )

    def raw(x):
        return x.cpu().contiguous().numpy().tobytes()

    data = bytearray()
    for r in records:
        t = items[r["name"]]
        if r["eligible"]:
            data.extend(struct.pack("<HHB3x", 0, r["n"], getattr(t, "shift", 0)))
        if r["block"]:
            assert (
                1 << t.shift == r["block"]
                and t.base.dtype == torch.int16
                and t.delta.dtype == torch.int8
            )
            data.extend(raw(t.base))
            data.extend(raw(t.delta))
        else:
            data.extend(raw(t))
    return bytes(data)


@torch.inference_mode()
def verify(tag):
    if torch.cuda.mem_get_info()[0] < 20992 * 2**20:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(
        2048 * 2**20 / torch.cuda.mem_get_info()[1]
    )
    path = create(tag)
    verify_tree(path)
    audit = read(TABLES / (tag + ".json"))
    samples = list(inputs(tag, 12))
    with standalone(path) as api:
        cli = importlib.import_module("stream_infer")
        evidence = cli.verify(path, [MODEL[tag]], machine=True)
        with api.IntegersOnly():
            net = cli.load_model(folder=path)
            values = [api.digest(net(x)) for x in samples]
        if values != audit["outputs"] or len(values) != 12:
            raise ValueError("Real frames differ")
        blob = image_bytes(net, tag, audit["modes"]["delta"]["tables"])
        rom = TABLES / "rom" / (tag + "-delta.bin")
        if len(blob) != SIZES[tag] or blob != rom.read_bytes():
            raise ValueError("Deployment table layout differs")
    write(
        TABLES / (tag + "-deployment.json"),
        {
            "profile": MODEL[tag],
            "manifest": evidence["manifest"],
            "qms": audit["qms"],
            "bytes": len(blob),
            "rom": sha(rom),
            "outputs": values,
            "code": sha(Path(__file__)),
            "kernels": evidence["machine"]["summary"]["kernels"],
        },
    )
    print(tag, len(blob), "ROM bytes verified; 12 B1 outputs equal")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=MODEL)
    verify(p.parse_args().tag)
