"""Interleaved single-device timing of fixed-input integer graph calls after model load."""

import argparse
import gc
import time
from statistics import median

import numpy as np
import torch

from infer import digest as output_digest
from infer import example, network
from region_layout import REGIONS, ROOT, read, write

from .data import digest, study
from .dev import BASE
from .selection import verify_ledgers


@torch.inference_mode()
def main(tag):
    root = study(tag)
    spec = verify_ledgers(tag)
    location = ROOT / "release_adaptive" / tag
    for path in location.glob("*.py"):
        if digest(path) != digest(ROOT / path.name):
            raise ValueError("Different packaged compute graph")
    dirs = {
        "w8": root / "packed" / BASE,
        **{tier: location / "weights" / tier for tier in spec["chosen"]},
    }
    if tag == "s16":
        dirs["reference"] = location.parent / "s16-6656/weights/mixed"
    else:
        for name in ("mixed", "initial", "base"):
            dirs["3338_" + name] = location.parent / "m04-3338/weights" / name
    models = {}
    observations = {}
    x = example(tag)
    torch.cuda.synchronize()
    for tier, path in dirs.items():
        gc.collect()
        start = torch.cuda.memory_allocated()
        t0 = time.monotonic()
        label, net = network(path)
        torch.cuda.synchronize()
        load_s = time.monotonic() - t0
        cost = torch.cuda.memory_allocated() - start
        if (
            label != tag
            or output_digest(net(x)) != read(path / "fixture.json")["output_sha256"]
        ):
            raise ValueError("Reproduction failed")
        observations[tier] = {
            "resident_cuda_allocated_bytes": cost,
            "load_seconds": load_s,
        }
        models[tier] = net
    repeats = 48
    warmup = 6
    result = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "input": list(x.shape),
        "warmup_per_case": warmup,
        "iterations_per_case": repeats,
        "models": observations,
    }
    for batch in (1, 8):
        pixels = x.repeat(batch, 1, 1, 1)
        names = list(models)
        samples = {k: [] for k in names}
        for _ in range(warmup):
            for k in names:
                models[k](pixels)
        torch.cuda.synchronize()
        for i in range(repeats):
            turn = i % len(names)
            order = names[turn:] + names[:turn]
            if (i // len(names)) % 2:
                order = order[::-1]
            for k in order:
                t = time.perf_counter_ns()
                models[k](pixels)
                torch.cuda.synchronize()
                samples[k].append((time.perf_counter_ns() - t) / 1e6)
        for k, times in samples.items():
            q = {
                "median_ms": median(times),
                "p10_ms": float(np.percentile(times, 10)),
                "p90_ms": float(np.percentile(times, 90)),
                "times_ms": times,
            }
            observations[k][str(batch)] = q
            print(
                tag,
                batch,
                k,
                "median",
                round(q["median_ms"], 4),
                "P90",
                round(q["p90_ms"], 4),
                flush=True,
            )
    write(root / "benchmark.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    main(p.parse_args().tag)
