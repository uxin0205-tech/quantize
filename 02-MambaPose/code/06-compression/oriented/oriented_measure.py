"""Audit every signed resident layout against the published expanded M04 models."""

import argparse
import gc
import importlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton

from infer import digest as output_digest
from infer import example
from region_layout import read

from .data import digest
from .m04_data import TAG, receipt
from .machine import require_integer, summarize
from .narrow_bench import interleaved
from .oriented_check import KINDS, TOTAL, restore
from .oriented_device import LAYOUTS
from .oriented_package import (
    DEST,
    NAME,
    ORIGINAL,
    OUT,
    RUNTIME,
    validate,
    variants,
    verified,
)
from .precision import intermediate, scenarios
from .resident_measure import products, real_batch, recorded
from .strict_audit import active, match
from .strict_check import Trace


def settings():
    return {
        label + "_" + mode: (label, mode)
        for label in variants()
        for mode in (
            LAYOUTS if label.endswith(("_x", "_y")) or label == "mixed" else ("auto",)
        )
    }


def compare_weights(ref, actual):
    old, new = products(ref), products(actual)
    if old.keys() != new.keys():
        raise ValueError("Missing products")
    tally = Counter()
    for key, op in new.items():
        orig = old[key]
        q, m, count, extra = restore(
            op.q.cpu().numpy(), op.mul.cpu().numpy(), op.wg, op.wbits, op.wbook
        )
        if (
            not np.array_equal(q.reshape(-1), orig.q.cpu().numpy().reshape(-1))
            or not np.array_equal(m, orig.mul.cpu().numpy().reshape(-1))
            or op.shift != orig.shift
            or op.wg != orig.wg
            or not torch.equal(op.bias, orig.bias)
        ):
            raise ValueError(("Different GPU weight", key))
        tally.update(
            products=1,
            coefficients=q.size,
            q_bytes=op.q.nbytes,
            mult_bytes=op.mul.nbytes,
            bytes=op.q.nbytes + op.mul.nbytes,
            flipped=count,
            extra_bytes=extra,
        )
        tally[KINDS[int(op.wbook)]] += 1
    return dict(tally)


def load(folder, label, mode):
    module = importlib.import_module("combined_device")
    with patch.object(module, "LAYOUT", mode):
        return importlib.import_module("stream_infer").load_model(label, folder)


def forward(net, inputs):
    with recorded(net) as log:
        outputs = {"probes": net(inputs["probes"])}
    for name in ("one", "real"):
        outputs[name] = net(inputs[name])
    torch.cuda.synchronize()
    return log, outputs


def trial(label, mode, inputs, trace, expected, fixture):
    parent = OUT / ORIGINAL
    with active(parent, False) as lib:
        tag, ref = lib.network(parent / "weights" / label)
        if tag != TAG or ref.unused:
            raise ValueError("Wrong reference")
        before, target = forward(ref, inputs)
    with trace.capture(), active(RUNTIME, True) as lib, lib.IntegersOnly() as guard:
        net = load(RUNTIME, label, mode)
        after, results = forward(net, inputs)
    if not trace.calls["_quotient"] or not trace.calls["_matmul"]:
        raise ValueError("Missing strict kernels")
    n = match(before, after)
    weights = compare_weights(ref, net)
    if (
        len(before) != 78
        or n != 4 * 7010824
        or weights != expected
        or weights["coefficients"] != TOTAL
    ):
        raise ValueError(
            ("Different product or weights", label, mode, weights, expected)
        )
    outputs = {}
    for name, values in results.items():
        match(list(values.items()), list(target[name].items()))
        outputs[name] = output_digest(values)
    if (
        outputs["one"] != fixture["output_sha256"]
        or not torch.equal(net.counts, ref.counts)
        or net.counts[:, 0].any()
        or int(net.counts[:, 1].sum()) != 847872 * sum(map(len, inputs.values()))
    ):
        raise ValueError("Different fixture or recurrent state")
    return {
        "weights": weights,
        "products": len(before),
        "product_outputs": n,
        "outputs": outputs,
        "scans": net.counts.tolist(),
        "ops": guard.ops,
        "types": sorted(guard.types),
        "kernels": sorted(trace.seen),
        "calls": dict(trace.calls),
    }


@torch.inference_mode()
def audit(probe=False):
    fp = validate(RUNTIME)
    rows = read(DEST / "layout.json")["cases"]
    spec = read(RUNTIME / "fixtures.json")["profiles"]
    real, rgb = real_batch(TAG)
    probes = scenarios(TAG)
    inputs = {"probes": probes, "one": probes[:1], "real": real}
    trace = Trace(intermediate)
    cases = {}
    for name, (label, mode) in settings().items():
        if probe and label != "qa_x":
            continue
        row = trial(
            label, mode, inputs, trace, rows[label]["totals"][mode], spec[label]
        )
        print(
            name,
            row["weights"]["bytes"],
            row["product_outputs"],
            len(trace.ir),
            flush=True,
        )
        cases[name] = row
    info = trace.disassemble()
    require_integer(info["binaries"])
    print(info["summary"], flush=True)
    if not probe:
        receipt(
            DEST / "audit.json",
            {
                "manifest": fp,
                "source": digest(Path(__file__)),
                "layout": digest(DEST / "layout.json"),
                "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(),
                "triton": triton.__version__,
                "real_input_sha256": rgb,
                "batches": {k: len(v) for k, v in inputs.items()},
                "cases": cases,
                "machine": info,
                "triton_cubin": trace.ir,
            },
        )


def checked(folder):
    fp = verified(folder)
    proof = read(DEST / "audit.json")
    spec = read(folder / "fixtures.json")["profiles"]
    cases = read(DEST / "layout.json")["cases"]
    if (
        proof["manifest"] != fp
        or proof["source"] != digest(Path(__file__))
        or proof["layout"] != digest(DEST / "layout.json")
        or proof["batches"] != {"one": 1, "probes": 4, "real": 11}
        or proof["cases"].keys() != settings().keys()
    ):
        raise ValueError("Unexpected signed weight study")
    machine = proof["machine"]
    require_integer(machine["binaries"])
    seen = set()
    outputs = {}
    for name, (label, mode) in settings().items():
        r = proof["cases"][name]
        if (
            r["weights"] != cases[label]["totals"][mode]
            or r["products"] != 78
            or r["product_outputs"] != 4 * 7010824
            or r["outputs"]["one"] != spec[label]["output_sha256"]
            or r["outputs"] != outputs.setdefault(label, r["outputs"])
            or any(s[0] for s in r["scans"])
            or sum(s[1] for s in r["scans"]) != 16 * 847872
            or not r["kernels"]
            or not r["ops"]
            or not r["types"]
            or set(r["types"])
            - {
                "torch." + t
                for t in ("bool", "int8", "uint8", "int16", "int32", "int64")
            }
        ):
            raise ValueError(("Signed audit mismatch", name))
        seen.update(r["kernels"])
    if (
        seen != machine["binaries"].keys()
        or seen != proof["triton_cubin"].keys()
        or machine["summary"] != summarize(machine["binaries"])
    ):
        raise ValueError("Incomplete signed-kernel audit")
    return proof


@torch.inference_mode()
def bench():
    folder = OUT / NAME
    proof = checked(folder)
    x = example(TAG)
    models, results = {}, {}
    with active(folder, True):
        for name, (label, mode) in settings().items():
            if not (label.startswith("qa_") or label == "mixed"):
                continue
            gc.collect()
            torch.cuda.synchronize()
            start = torch.cuda.memory_allocated()
            net = load(folder, label, mode)
            torch.cuda.synchronize()
            resident = torch.cuda.memory_allocated() - start
            r = proof["cases"][name]
            if (
                resident < r["weights"]["bytes"]
                or output_digest(net(x)) != r["outputs"]["one"]
            ):
                raise ValueError("Unmatched model")
            models[name] = net
            results[name] = {"resident_bytes": resident}
        out = interleaved(models, results, x, OUT / (NAME + "-adaptive.zip"))
    receipt(DEST / "benchmark.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "audit", "bench"))
    args = p.parse_args()
    if args.action == "bench":
        bench()
    else:
        audit(args.action == "probe")
