"""Assemble one four-region choice from the M04 viewer and audit its stand-alone ZIP."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from infer import network
from region_audit import verify
from region_dev import Pose
from region_layout import read, write

from .audit import Reference
from .export_profile import export, select
from .m04_data import TAG, prepare
from .machine import require_integer
from .precision import intermediate, scenarios
from .six_select import REGION, fingerprint, known
from .storage import Bank, policy
from .stream_decode import recover
from .stream_fit import OPTIONS, stream
from .stream_fit import prepare as parts
from .stream_package import catalog, scripts, write_runtime
from .strict_audit import active
from .strict_check import Trace


def materialize(key, cap, dest):
    proposal = known()
    options = policy(TAG, key)
    chosen = {}
    for z, m in options.items():
        if m not in proposal["choices"][z]:
            raise ValueError(("Unknown method for this region", z, m))
        chosen[z] = proposal["choices"][z][m]
    bank = Bank(TAG)
    for z in REGION:
        if fingerprint(bank, z, options[z]) != chosen[z]["identity"]:
            raise ValueError(("Different region weights", z))
    report = bank.export(key, dest)
    bank.verify_file(key, dest)
    size = report["model_bytes"]
    expected = read(bank.root / "dev/w8_w8_w8_w8.json")["model_bytes"] + sum(
        v["bytes"] for v in chosen.values()
    )
    if size != expected or (cap is not None and size > cap):
        raise ValueError(("Model size outside requested budget", size, expected, cap))
    report["matrix_count"] = sum(bank.counts.values())
    return report, bank


def pack(folder):
    data = parts(folder)
    blobs = {}
    for mode, (_, _, selector) in OPTIONS.items():
        if selector:
            continue
        blob, _ = stream(data, mode)
        if recover(blob) != data[0]:
            raise ValueError("Integer payload changed while coding")
        blobs[mode] = blob
    best = min(blobs, key=lambda k: len(blobs[k]))
    return blobs[best], best, {m: len(b) for m, b in blobs.items()}


def bundle(key, model, blob, stage, out):
    spec = catalog(TAG, ["w8"])
    checksum = hashlib.sha256(blob).hexdigest()
    spec.update(
        default=key,
        modes={},
        files={key: checksum},
        profiles={
            key: {
                "weight": key,
                "mode": "base",
                "scans": model["scan_saturations_updates"],
                "output_sha256": model["output_sha256"],
            }
        },
    )
    files = {name: code.encode() for name, code in scripts(TAG).items()}
    files["fixtures.json"] = json.dumps(spec, indent=2).encode()
    files["models/" + key + ".qms"] = blob
    source = stage / "runtime"
    write_runtime(source, files)
    name, requested = select(source, key)
    archive = out / (name + ".zip")
    _, sha = export(source, key, archive)
    with ZipFile(archive) as z:
        if z.namelist() != [name + "/" + k for k in sorted(requested)] or any(
            z.read(name + "/" + k) != v for k, v in requested.items()
        ):
            raise ValueError("Wrong single-profile archive")
        z.extractall(stage)
    return stage / name, {
        "filename": archive.name,
        "sha256": sha,
        "qms": checksum,
        "model_bytes": len(blob),
        "zip_bytes": archive.stat().st_size,
    }


class Check:
    def __init__(self, strict, standard, guard, trace):
        self.strict = strict
        self.standard = standard
        self.guard = guard
        self.trace = trace
        self.compared = 0
        self.counts = strict.counts
        self.types = set()

    def reset(self):
        self.counts.zero_()
        self.standard.counts.zero_()

    def __call__(self, x):
        expected = self.standard(x)
        with self.guard() as guard, self.trace.capture():
            out = self.strict(x)
        self.types.update(guard.types)
        if (
            out.keys() != expected.keys()
            or any(
                v.dtype != expected[k].dtype or not torch.equal(v, expected[k])
                for k, v in out.items()
            )
            or not torch.equal(self.standard.counts, self.counts)
            or self.counts[:, 0].any()
        ):
            raise ValueError("Different strict outputs or SS2D saturation")
        self.compared += sum(v.numel() for v in out.values())
        return out


@torch.inference_mode()
def build(key, cap, target, dev):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        # Python 3.11 can return a relative name here. Standalone imports use
        # absolute __file__ paths and must match the extracted directory.
        stage = Path(tmp).resolve()
        out = stage / "deliver"
        out.mkdir()
        raw = stage / "raw"
        report, bank = materialize(key, cap, raw)
        blob, mode, sizes = pack(raw)
        if cap is not None and len(blob) > cap:
            raise ValueError("Encoded weight file exceeds budget")
        if dev:
            prepare()
        else:
            from archive import setup_env

            setup_env(TAG)
        verify(Reference(bank), report, raw)
        fixture = read(raw / "fixture.json")
        folder, proof = bundle(key, fixture, blob, stage, out)
        label, net = network(raw)
        if label != TAG or net.unused:
            raise ValueError("Incomplete integer network")
        probe = scenarios(TAG)
        dataset = Pose() if dev else None
        trace = Trace(intermediate)
        with active(folder, True) as lib:
            with lib.IntegersOnly(), trace.capture():
                model = importlib.import_module("stream_infer").load_model(key, folder)
            compare = Check(model, net, lib.IntegersOnly, trace)
            with trace.capture():
                # Only strict program kernels belong in the instruction audit.
                with lib.IntegersOnly():
                    exact = model(probe[:1])
                if lib.digest(exact) != fixture["output_sha256"]:
                    raise ValueError("Fixture mismatch")
            compare.reset()
            compare(probe)
            if dataset:
                compare.reset()
                with TemporaryDirectory(dir=stage) as work:
                    metrics = dataset.score(compare, Path(work))
                report["development"] = {**metrics, "data": dataset.data}
        rows = trace.disassemble()
        machine = require_integer(rows["binaries"])
        if machine != rows["summary"] or set(trace.ir) != set(rows["binaries"]):
            raise ValueError("Incomplete instruction trace")
        report.update(
            archive=proof,
            mode=mode,
            encodings=sizes,
            compared=compare.compared,
            types=sorted(compare.types),
            machine=machine,
        )
        write(out / "evidence.json", report)
        write(out / "kernels.json", rows)
        out.rename(target)
    print(target, report["archive"], "checked", report["compared"])
    if dev:
        print("Development AP", report["development"]["metrics"]["AP"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "key", help="Four regional choices in the order shown in the viewer"
    )
    parser.add_argument(
        "--budget",
        type=int,
        help="Maximum bytes of the uncompressed integer model and the .qms",
    )
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument(
        "--dev", action="store_true", help="Also evaluate all 1,461 development boxes"
    )
    args = parser.parse_args()
    policy(TAG, args.key)
    build(args.key, args.budget, args.out or Path("experiments") / args.key, args.dev)
