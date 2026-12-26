"""Measure GPU residency, warm latency and extra allocations for complete profiles."""

import gc

import torch

from infer import digest as output_digest
from infer import example
from region_layout import read

from .combined_data import NAME, NAMES, ROOT, deployed, metadata
from .combined_package import verified
from .m04_data import TAG, receipt
from .narrow_bench import interleaved
from .resident_build import OUT
from .resident_measure import products


@torch.inference_mode()
def main():
    verified()
    x = example(TAG)
    models = {}
    results = {}
    cases = read(ROOT / "verified.json")["cases"]
    for name in NAMES:
        gc.collect()
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        model, row = deployed(name)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated() - start
        ops = products(getattr(model, "net", model))
        matrix = sum(op.q.nbytes for op in ops.values())
        gains = sum(op.mul.nbytes for op in ops.values())
        w = cases[name]["weights"]
        if (
            matrix != w["device_bytes"]
            or gains != w["multipliers"]
            or resident < matrix + gains
            or output_digest(model(x)) != row["output_sha256"]
        ):
            raise ValueError(("Incomplete GPU weights or wrong outputs", name))
        results[name] = {
            **metadata(name),
            "grid_bytes": matrix,
            "gain_bytes": gains,
            "resident_bytes": resident,
        }
        models[name] = model
    out = interleaved(models, results, x, OUT / (NAME + "-adaptive.zip"))
    receipt(ROOT / "benchmark.json", out)


if __name__ == "__main__":
    main()
