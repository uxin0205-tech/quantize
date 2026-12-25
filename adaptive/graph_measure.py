"""Verify integer CUDA graph replay against eager execution on changing crops."""

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
import triton

from infer import digest as output_digest
from region_layout import read

from .data import digest
from .graph_replay import Replay
from .machine import collect, require_integer
from .m04_data import receipt
from .precision import intermediate, scenarios
from .resident_measure import real_batch
from .strict_audit import active, load, match, settings
from .strict_check import Trace
from .strict_source import OUT, PARENTS, path, validated


def hardware(tag):
    strict = validated(tag)
    proof = read(path(tag) / "verified.json")
    return {
        "strict": strict,
        "standard": proof["parent"],
        "proof": digest(path(tag) / "verified.json"),
        "runtime": digest(Path(__file__).with_name("graph_replay.py")),
        "experiment": digest(Path(__file__)),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "device": torch.cuda.get_device_name(),
    }


def ordered(tag):
    for strict in (True, False):
        folder = OUT / (tag + "-strict" if strict else PARENTS[tag])
        for name, fixture in settings(tag, folder).items():
            yield folder, strict, name, fixture


def row_id(name, strict, batch):
    return f"{name}_{'strict' if strict else 'standard'}_{batch}"


def changing(probes, real, batch):
    if batch == 1:
        return [
            probes[:1],
            real[2:3],
            real[9:10],
            probes[1:2],
            probes[2:3],
            probes[3:],
            probes[:1],
        ]
    if batch == 8:
        # Keep the camera samples at native dimensions. Only pad the four
        # synthetic probes for the mixed batch.
        if probes.shape[-2:] != real.shape[-2:]:
            if probes.shape[-2:] != (384, 640) or real.shape[-2:] != (384, 672):
                raise ValueError("Unexpected detector canvas")
            probes = torch.nn.functional.pad(probes, (16, 16), value=114)
        full = torch.cat([probes, real[:4]])
        return [real[:8], real[3:11], full, full.flip(0), real[:8]]
    raise ValueError(batch)


def same(x, y):
    if x.keys() != y.keys():
        raise ValueError("Graph output structure")
    return match(list(x.items()), list(y.items()))


def trial(tag, model, inputs, lib, trace, fixture, expected, strict):
    x = inputs[0]
    if tag == "m04":
        model.counts.zero_()
    guard = lib.IntegersOnly()
    with trace.capture():
        graphs = {}
        for sample in inputs:
            if sample.shape not in graphs:
                graphs[sample.shape] = Replay(model, sample, audit=lambda: guard)
        graph = graphs[x.shape]
    kernels = set(trace.seen)
    additional = {}
    if strict:
        missing = kernels - set(expected["kernels"])
        if not kernels or (missing and (tag != "s16" or len(graphs) != 2)):
            raise ValueError(("Different strict graph kernels", len(missing)))
        if missing:
            # The original strict audit covered native B8/B11, but only the
            # published 640-wide fixture for B1. Disassemble the extra B1 kernels.
            additional = collect(
                {k: trace.ir[k] for k in missing},
                {k: trace.binaries[k] for k in missing},
            )["binaries"]
            require_integer(additional)
    if tag == "m04" and model.counts.any():
        raise ValueError("Capture advanced diagnostics")
    with lib.IntegersOnly() as eager:
        original = [model(i) for i in inputs]
    if tag == "m04":
        scans = model.counts.clone()
        model.counts.zero_()
    # Keep all returned tensors live. Aliasing a static graph output would give
    # the last batch for every row and fail the elementwise comparison.
    copied = []
    for i in inputs:
        tmp = i.transpose(-2, -1).contiguous().transpose(-2, -1)
        copied.append(graphs[tmp.shape](tmp))
    size = sum(same(a, b) for a, b in zip(original, copied, strict=True))
    hashes = [output_digest(v) for v in copied]
    if hashes[0] != hashes[-1] or len({str(v) for v in hashes}) < 2:
        raise ValueError("Stale input buffers")
    if len(x) == 1 and hashes[0] != fixture["output_sha256"]:
        raise ValueError("Published example changed")
    if tag == "m04" and (
        not torch.equal(model.counts, scans)
        or int(scans[:, 0].sum())
        or int(scans[:, 1].sum()) != sum(map(len, inputs)) * 847872
    ):
        raise ValueError("Replay counts or saturation")
    if not guard.ops or not eager.ops or set(guard.types) - set(eager.types):
        raise ValueError("Incomplete captured graph")
    for invalid in (x[:0], x[:, :, :-1], x.char()):
        try:
            graph(invalid)
        except ValueError:
            pass
        else:
            raise ValueError("Captured invalid batch or dtype")
    alt = torch.cuda.Stream()
    with torch.cuda.stream(alt):
        try:
            graph(x)
        except RuntimeError:
            pass
        else:
            raise ValueError("Accepted a second CUDA stream")
    return {
        "batch": len(x),
        "passes": len(inputs),
        "output_elements": size,
        "digest": hashes,
        "kernels": sorted(kernels),
        "canvases": [list(s) for s in graphs],
        "additional": additional,
        "types": sorted(guard.types),
        "capture_ops": guard.ops,
        "constants": len(graph.constants.values),
        "scans": scans.tolist() if tag == "m04" else [],
    }


def latency(model, batch):
    gc.collect()
    torch.cuda.synchronize()
    used = torch.cuda.memory_allocated()
    start = time.perf_counter_ns()
    graph = Replay(model, batch)
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    persistent = torch.cuda.memory_allocated() - used
    methods = {"eager": model, "graph": graph}
    for _ in range(6):
        for fn in methods.values():
            fn(batch)
    torch.cuda.synchronize()
    stats = {}
    for key, fn in methods.items():
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn(batch)
        torch.cuda.synchronize()
        stats[key] = {
            "transient": torch.cuda.max_memory_allocated() - base,
            "samples_ms": [],
        }
    for j in range(48):
        for k in ["eager", "graph"] if j % 2 == 0 else ["graph", "eager"]:
            start = time.perf_counter_ns()
            methods[k](batch)
            torch.cuda.synchronize()
            stats[k]["samples_ms"].append((time.perf_counter_ns() - start) / 1e6)
    for row in stats.values():
        row["median_ms"] = float(np.median(row["samples_ms"]))
    same(model(batch), graph(batch))
    return {"graph_ms_to_capture": ms, "pool_allocated": persistent, **stats}


@torch.inference_mode()
def run(tag, action):
    h = hardware(tag)
    root = path(tag) / "graph"
    proof = read(path(tag) / "verified.json")
    if action == "bench":
        if read(root / "checks.json")["identity"] != h:
            raise ValueError("Unverified replay")
        if (root / "timing.json").exists():
            raise FileExistsError(root / "timing.json")
    real, sha = real_batch(tag)
    probes = scenarios(tag)
    if sha != proof["real_input_sha256"]:
        raise ValueError("Unexpected crop order")
    trace = Trace(intermediate)
    data = {}
    for folder, strict, name, fixture in ordered(tag):
        if action == "probe" and name != ("w5447_both" if tag == "m04" else "balanced"):
            continue
        gc.collect()
        with active(folder, strict) as lib:
            model = load(tag, lib, folder, name)
            for n in (1, 8):
                if action == "bench":
                    r = latency(model, real[:n])
                    out = (r["eager"]["median_ms"], r["graph"]["median_ms"])
                else:
                    r = trial(
                        tag,
                        model,
                        changing(probes, real, n),
                        lib,
                        trace,
                        fixture,
                        proof["cases"][name],
                        strict,
                    )
                    out = (r["output_elements"], len(r["kernels"]))
                label = row_id(name, strict, n)
                data[label] = r
                if (
                    not strict
                    and action != "bench"
                    and data[row_id(name, True, n)]["digest"] != r["digest"]
                ):
                    raise ValueError("Different engines on the same crops")
                print(label, *out, flush=True)
            del model
    if action == "probe":
        if len(data) != 4:
            raise ValueError("Missing probe")
        return
    if len(data) != 4 * len(proof["cases"]):
        raise ValueError("Missing graph profile")
    payload = {"identity": h, "profiles": data}
    if action == "bench":
        payload.update(warmup=6, samples=48, checks=digest(root / "checks.json"))
        receipt(root / "timing.json", payload)
    else:
        payload["triton_cubin"] = trace.ir
        receipt(root / "checks.json", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=PARENTS)
    p.add_argument("action", choices=("probe", "verify", "bench"))
    a = p.parse_args()
    run(a.tag, a.action)
