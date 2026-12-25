"""Interleaved inference latency and incremental allocated CUDA peak for packed inputs."""

import statistics
import time

import numpy as np
import torch

from infer import digest as output_digest
from infer import example

from .act_package import NAME, OUT, profiles
from .act_study import ROOT
from .activation_infer import load_model
from .data import digest
from .m04_data import TAG, receipt
from .package import verify_bundle


@torch.inference_mode()
def main():
    folder = OUT / NAME
    verify_bundle(NAME, OUT)
    x = example(TAG)
    models = {}
    results = {}
    options = profiles()
    for label in (
        "a8",
        "balanced",
        "compact",
        "small",
        "range16",
        "range8",
        "std4",
        "peak4",
        "std6",
        "peak6",
    ):
        if label not in options:
            continue
        model, info = load_model(label, folder)
        if (
            info["key"] != options[label]
            or output_digest(model(x)) != info["output_sha256"]
        ):
            raise ValueError(
                "Packaged activation inference differs from the verification pass"
            )
        models[label] = model
        results[label] = {"key": info["key"]}
    order = list(models)
    warm = 6
    reps = 48
    out = {
        "package": digest(OUT / (NAME + "-adaptive.zip")),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "samples": reps,
        "warmup": warm,
        "models": results,
    }
    for batch in (1, 8):
        rgb = x.repeat(batch, 1, 1, 1)
        times = {k: [] for k in order}
        for _ in range(warm):
            for k in order:
                models[k](rgb)
        torch.cuda.synchronize()
        for k in order:
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            models[k](rgb)
            torch.cuda.synchronize()
            results[k][str(batch)] = {
                "peak_allocated_above_idle": torch.cuda.max_memory_allocated() - before
            }
        for it in range(reps):
            split = it % len(order)
            cycle = order[split:] + order[:split]
            if (it // len(order)) % 2:
                cycle = cycle[::-1]
            for k in cycle:
                start = time.perf_counter_ns()
                models[k](rgb)
                torch.cuda.synchronize()
                times[k].append((time.perf_counter_ns() - start) / 1e6)
        for k, values in times.items():
            results[k][str(batch)].update(
                median_ms=statistics.median(values),
                p10_ms=float(np.percentile(values, 10)),
                p90_ms=float(np.percentile(values, 90)),
                samples_ms=values,
            )
            print(
                batch,
                k,
                round(statistics.median(values), 3),
                results[k][str(batch)]["peak_allocated_above_idle"],
                flush=True,
            )
    receipt(ROOT / "benchmark.json", out)


if __name__ == "__main__":
    main()
