"""Prove equivalence of two deployed execution paths and audit generated instructions."""

import argparse
import gc
import importlib
import os
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton

from infer import digest as output_digest
from infer import example
from region_layout import read

from .data import digest
from .m04_data import receipt
from .machine import require_integer
from .narrow_bench import interleaved
from .package import verify_bundle
from .precision import intermediate, scenarios
from .resident_measure import real_batch, recorded, standalone
from .strict_arithmetic import run as arithmetic
from .strict_check import Trace
from .strict_source import OUT, PARENTS, path, stage, validated


def settings(tag, folder):
    if tag == "m04":
        return read(folder / "profiles.json")["settings"]
    return {
        d.name: read(d / "fixture.json") for d in sorted((folder / "weights").iterdir())
    }


@contextmanager
def active(folder, strict):
    with (
        patch.dict(os.environ, {"DISABLE_PTXAS_OPT": "1" if strict else "0"}),
        standalone(folder) as runtime,
    ):
        yield runtime


class Capture:
    def __init__(self):
        self.values = []
        self.enabled = False

    def inputs(self, op, x, a, d, y):
        if self.enabled:
            self.values.extend(
                [(op.name + ".operand", a.clone()), (op.name + ".scale", d.clone())]
            )

    def boundary(self, zone, key, x, block):
        if self.enabled:
            self.values.extend(
                [
                    (key + ".codes", block.codes.clone()),
                    (key + ".headers", block.headers.clone()),
                ]
            )


def load(tag, runtime, folder, name, observer=None):
    if tag == "m04":
        attach = (observer.inputs, observer.boundary) if observer else ()
        model, _ = importlib.import_module("combined_infer").load_model(
            name, folder, *attach
        )
    else:
        check, model = runtime.network(folder / "weights" / name)
        if check != tag:
            raise ValueError("Invalid model identifier")
    if model.unused:
        raise ValueError("Unexpected unused parameters")
    return model


def match(a, b):
    size = 0
    for (s, x), (t, y) in zip(a, b, strict=True):
        if s != t or x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
            raise ValueError(
                ("Tensor mismatch", s, t, x.shape, y.shape, x.dtype, y.dtype)
            )
        size += x.numel()
    return size


def trial(tag, folder, name, inputs, trace, fixture):
    # The original reference runs with its usual optimized compiler flags.
    parent = OUT / PARENTS[tag]
    first, second = Capture(), Capture()
    with active(parent, False) as ref:
        original = load(tag, ref, parent, name, first)
        with recorded(getattr(original, "net", original)) as before:
            first.enabled = True
            expected = {"probes": original(inputs["probes"])}
            first.enabled = False
        for s, x in inputs.items():
            if s != "probes":
                expected[s] = original(x)
        torch.cuda.synchronize()
    with trace.capture(), active(folder, True) as lib, lib.IntegersOnly() as guard:
        model = load(tag, lib, folder, name, second)
        if not torch.equal(lib.example(tag), inputs["one"]):
            raise ValueError("Different generated pixels")
        with recorded(getattr(model, "net", model)) as after:
            second.enabled = True
            actual = {"probes": model(inputs["probes"])}
            second.enabled = False
        for s, x in inputs.items():
            if s != "probes":
                actual[s] = model(x)
        torch.cuda.synchronize()
    if not trace.calls["_quotient"] or not trace.calls["_matmul"]:
        raise ValueError("Missing integer division or attention")
    n = match(before, after)
    m = match(first.values, second.values)
    if not n or not before:
        raise ValueError("No products checked")
    outputs = {}
    for s, y in expected.items():
        match(list(y.items()), list(actual[s].items()))
        outputs[s] = output_digest(actual[s])
    if outputs["one"] != fixture["output_sha256"]:
        raise ValueError(("Wrong published fixture output", name))
    row = {
        "products": len(before),
        "product_outputs": n,
        "codes_and_headers": m,
        "operand_and_feature_tensors": len(second.values),
        "outputs": outputs,
        "kernels": sorted(trace.seen),
        "calls": dict(trace.calls),
        "torch_ops": guard.ops,
        "torch_types": sorted(guard.types),
    }
    if tag == "m04":
        if (
            len(before) != 78
            or n != 4 * 7010824
            or len(second.values) != 2 * (78 + 164 * int(bool(fixture["features"])))
        ):
            raise ValueError(
                ("Incomplete operand comparison", name, row["products"], n, m)
            )
        if (
            not torch.equal(original.counts, model.counts)
            or model.counts[:, 0].any()
            or int(model.counts[:, 1].sum()) != 847872 * sum(map(len, inputs.values()))
        ):
            raise ValueError("Different state transitions")
        row["scans"] = model.counts.tolist()
    return row


@torch.inference_mode()
def audit(tag):
    base = path(tag)
    folder = base / "runtime"
    if not folder.exists():
        base.mkdir(parents=True, exist_ok=True)
        stage(tag, folder)
    parent = OUT / PARENTS[tag]
    options = settings(tag, folder)
    if len(options) != {"m04": 25, "s16": 4}[tag] or settings(tag, parent) != options:
        raise ValueError("Unexpected profiles")
    real, rgb = real_batch(tag)
    probes = scenarios(tag)
    inputs = {"probes": probes, "one": probes[:1], "real": real, "eight": real[:8]}
    trace = Trace(intermediate)
    with patch.dict(os.environ, {"DISABLE_PTXAS_OPT": "1"}):
        check = arithmetic()
    cases = {}
    for k, info in options.items():
        row = trial(tag, folder, k, inputs, trace, info)
        cases[k] = row
        print(
            k,
            row["products"],
            row["product_outputs"],
            row["codes_and_headers"],
            len(trace.ir),
            flush=True,
        )
    if set(trace.ir) != {h for r in cases.values() for h in r["kernels"]}:
        raise ValueError("Unused binaries")
    proof = {
        "tag": tag,
        "parent": verify_bundle(PARENTS[tag], OUT),
        "manifest": digest(folder / "SHA256SUMS"),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "batches": {s: len(x) for s, x in inputs.items()},
        "real_input_sha256": rgb,
        "quotient_checks": check,
        "triton_cubin": trace.ir,
        "cases": cases,
    }
    info = trace.disassemble()
    print(info["summary"], flush=True)
    proof["machine"] = info
    require_integer(info["binaries"])
    receipt(base / "verified.json", proof)


@torch.inference_mode()
def bench(tag):
    validated(tag)
    strict = OUT / (tag + "-strict")
    parent = OUT / PARENTS[tag]
    x = example(tag)
    data = {}
    models = {}
    for key, info in settings(tag, strict).items():
        for folder, suffix in ((parent, "default"), (strict, "strict")):
            label = key + "_" + suffix
            with active(folder, folder == strict) as lib:
                gc.collect()
                torch.cuda.synchronize()
                start = torch.cuda.memory_allocated()
                model = load(tag, lib, folder, key)
                torch.cuda.synchronize()
                data[label] = {"resident_bytes": torch.cuda.memory_allocated() - start}
                if output_digest(model(x)) != info["output_sha256"]:
                    raise ValueError("Unexpected fixture")
                model(x.repeat(8, 1, 1, 1))
                models[label] = model
    out = interleaved(models, data, x, OUT / (tag + "-strict-adaptive.zip"))
    out["reference"] = verify_bundle(PARENTS[tag], OUT)
    receipt(path(tag) / "benchmark.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=PARENTS)
    p.add_argument("action", choices=("audit", "bench"))
    a = p.parse_args()
    (audit if a.action == "audit" else bench)(a.tag)
