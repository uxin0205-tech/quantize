"""Run a stand-alone strict M04 archive on all official detection boxes."""

import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .act_formal import evaluate_models
from .combined_data import WEIGHTS, directory
from .data import digest, study
from .export_profile import select
from .formal_checkpoint import Input, Saved
from .m04_data import TAG, prepare, receipt
from .machine import require_integer
from .precision import intermediate
from .resident_build import OUT
from .stream_fit import sources
from .stream_package import contents, write_runtime
from .strict_audit import active
from .strict_check import Trace

ROOT = study(TAG) / "stream/coco"
FIELDS = ("xy", "score", "selected")


def scores(label):
    """Locate the earlier score by immutable weight and feature recipe."""
    weight, _, mode = label.partition("_")
    src = sources(TAG)[weight]
    fields = read(src / "fixture.json")
    if weight in WEIGHTS:
        folder = directory(weight + "_" + (mode or "base"))
    else:
        if mode:
            raise ValueError("Unexpected profile")
        key = "_".join(
            fields["region_policy"][z]
            for z in ("backbone", "ss2d", "transformer", "readout")
        )
        root = study(TAG) if weight == "w4447" else src.parents[1]
        folder = root / "formal" / key / "coco"
    doc = read(folder / "scores.json")
    if doc["payload_sha256"] != fields["payload_sha256"] or doc["split"] != "val":
        raise ValueError(("Unexpected score", label))
    return folder


def json_hash(folder):
    with gzip.open(folder / "integer.predictions.json.gz", "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def compare(folder, older):
    # The gzip timestamp and NumPy container can vary. Compare the actual results.
    current, previous = [read(f / "scores.json") for f in (folder, older)]
    r = current["results"]
    if (
        current["payload_sha256"] != previous["payload_sha256"]
        or previous.get("crop_ids", current["crop_ids"]) != current["crop_ids"]
        or r != previous["results"]
        or (r["crops"], r["images"]) != (104125, 5000)
        or any(x[0] for x in r["scan_saturations_updates"])
        or sum(x[1] for x in r["scan_saturations_updates"]) != 847872 * 104125
    ):
        raise ValueError("Strict results differ from evaluation")
    log = json_hash(folder)
    if log != json_hash(older):
        raise ValueError("Different COCO predictions")
    counted = 0
    with (
        np.load(folder / "integer.matches.npz", allow_pickle=False) as a,
        np.load(older / "integer.matches.npz", allow_pickle=False) as b,
    ):
        if set(a.files) != set(b.files) or set(a.files) != {
            "image_ids",
            "scores",
            "tp",
            "fp",
            "offsets",
            "ngt",
        }:
            raise ValueError("Incomplete matches")
        for k in a.files:
            x, y = a[k], b[k]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                raise ValueError(("Different COCO matches", k))
            counted += x.size
    return {
        "original": str(older.relative_to(PROJECT)),
        "reference": digest(older / "scores.json"),
        "predictions": log,
        "match_values": counted,
        "crop_ids": current["crop_ids"],
        "results": r,
    }


def isolated(label, stage):
    # Recreate exactly the bytes that the single-profile command distributes.
    source = stage / "stream"
    write_runtime(source, contents(TAG, [label.split("_")[0]]))
    name, files = select(source, label)
    dest = stage / name
    for f, raw in files.items():
        fn = dest / f
        fn.parent.mkdir(exist_ok=True, parents=True)
        fn.write_bytes(raw)
    if not (dest / "SHA256SUMS").exists():
        raise ValueError("No standalone manifest")
    return dest


class Strict:
    def __init__(self, label, folder, runtime):
        self.guard = runtime.IntegersOnly
        self.trace = Trace(intermediate)
        self.graph = None
        self.bound = importlib.import_module("graph_replay").Replay
        with self.trace.capture(), self.guard() as guard:
            loader = importlib.import_module("stream_infer")
            self.net = loader.load_model(label, folder)
        self.counts = self.net.counts
        self.types = set(guard.types)
        self.batches = 0

    def __call__(self, rgb):
        out = []
        with self.trace.capture(), self.guard() as guard:
            for x in rgb.split(16):
                if len(x) < 16:
                    out.append(self.net(x))
                    continue
                if self.graph is None:
                    self.graph = self.bound(self.net, x, audit=self.guard)
                if self.batches % 200 == 0:
                    s = self.counts.clone()
                    check = self.net(x)
                    scans = self.counts.clone()
                    self.counts.copy_(s)
                ans = self.graph(x)
                if self.batches % 200 == 0 and (
                    not torch.equal(scans, self.counts)
                    or any(not torch.equal(check[k], ans[k]) for k in FIELDS)
                ):
                    raise ValueError("Replay did not reproduce integer outputs")
                self.batches += 1
                out.append(ans)
            values = {k: torch.cat([v[k] for v in out]) for k in FIELDS}
        self.types.update(guard.types)
        return values


def stamp(folder):
    return {
        "runtime": digest(folder / "SHA256SUMS"),
        "source": digest(Path(__file__)),
        "chunks": digest(Path(__file__).with_name("formal_checkpoint.py")),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }


@torch.inference_mode()
def run(label, probe):
    old = scores(label)
    ROOT.mkdir(exist_ok=True, parents=True)
    target = ROOT / label
    if (target / "proof.json").is_file() and not probe:
        return validate(label)
    prepare()
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        folder = isolated(label, stage)
        identity = stamp(folder)
        previous = read(old / "scores.json")
        meta = {"weights": previous["payload_sha256"], **identity}
        with active(folder, True) as lib:
            model = Strict(label, folder, lib)
            if probe:
                # Exercise the real 32/29 batch pattern and compare with direct execution.
                x = lib.example(TAG)
                for n in (32, 29):
                    pixels = (
                        x.expand(n, -1, -1, -1)
                        + torch.arange(n, device=x.device, dtype=torch.uint8)[
                            :, None, None, None
                        ]
                    )
                    before = model.counts.clone()
                    direct = model.net(pixels)
                    after = model.counts.clone()
                    model.counts.copy_(before)
                    out = model(pixels)
                    if not torch.equal(model.counts, after) or any(
                        not torch.equal(direct[k], out[k]) for k in FIELDS
                    ):
                        raise ValueError("Batching mismatch")
                print(
                    "probe",
                    label,
                    model.counts.tolist(),
                    torch.cuda.max_memory_reserved() // 1024**2,
                    flush=True,
                )
            else:
                net = Saved(model, ROOT / "chunks" / label, meta, Input())
                dest = stage / "scored"
                tempout = stage / "metrics"
                tempout.mkdir()
                evidence = {}

                def verify(_):
                    evidence.update(compare(dest, old))

                evaluate_models(
                    {label: net},
                    tempout,
                    lambda k: (meta, identity["runtime"]),
                    lambda k: dest,
                    verify,
                )
                if net.pos != 3253 or not evidence:
                    raise ValueError("Incomplete batches")
            rows = model.trace.disassemble()
            info = require_integer(rows["binaries"])
            if info != rows["summary"] or set(model.trace.ir) != set(rows["binaries"]):
                raise ValueError("Incomplete instruction trace")
            print("machine", info["kernels"], info["with_fp_opcode"], flush=True)
            if not probe:
                write(dest / "kernels.json", rows)
                receipt(
                    dest / "proof.json",
                    {
                        "profile": label,
                        **evidence,
                        **meta,
                        "types": sorted(model.types),
                        "machine": info,
                        "kernel_hash": digest(dest / "kernels.json"),
                    },
                )
                dest.rename(target)


def validate(label):
    folder = ROOT / label
    data = read(folder / "proof.json")
    obs = compare(folder, scores(label))
    machine = read(folder / "kernels.json")
    if (
        any(data[k] != v for k, v in obs.items())
        or data["profile"] != label
        or data["source"] != digest(Path(__file__))
        or data["chunks"] != digest(Path(__file__).with_name("formal_checkpoint.py"))
        or data["kernel_hash"] != digest(folder / "kernels.json")
        or data["machine"] != require_integer(machine["binaries"])
        or data["machine"] != machine["summary"]
    ):
        raise ValueError("Inconsistent full validation report")
    return data


def confirm(label):
    proof = validate(label)
    name, files = select(OUT / "m04-stream", label)
    if hashlib.sha256(files["SHA256SUMS"]).hexdigest() != proof["runtime"]:
        raise ValueError("Different published runtime")
    archive = PROJECT / "deploy/m04" / (name + ".zip")
    if archive.exists():
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != [name + "/" + k for k in sorted(files)] or any(
                z.read(name + "/" + k) != v for k, v in files.items()
            ):
                raise ValueError("Different ZIP")
        proof["archive"] = digest(archive)
    return proof


def report(out):
    data = {
        p.parent.name: confirm(p.parent.name) for p in sorted(ROOT.glob("*/proof.json"))
    }
    if not data or len({v["crop_ids"] for v in data.values()}) != 1:
        raise ValueError("No common validation split")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "m04-stream-coco.json").open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print([(k, d["results"]["scores"]["AP"]) for k, d in data.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "run", "report"))
    p.add_argument("profile", nargs="?", default="w6467")
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    a = p.parse_args()
    if a.action == "report":
        report(a.out)
    else:
        run(a.profile, a.action == "probe")
