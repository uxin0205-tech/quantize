"""Reconstruct GPU codes and compare product outputs for the selected 6 MB layouts."""

import argparse

import torch
import triton

from .data import digest
from .m04_data import TAG, receipt
from .precision import scenarios
from .resident_measure import benchmark, real_batch, run_one
from .six_package import bundle
from .six_select import ROOT, labels


def options():
    return {name: (name, k, None) for name, k in labels().items()}


@torch.inference_mode()
def main(job):
    folder = bundle.stage()
    if job == "bench":
        return benchmark(TAG, folder, ROOT, opts=options(), root=ROOT)
    real, rgb = real_batch(TAG)
    batch = scenarios(TAG)
    compiled, cache, records = {}, {}, {}
    for name, opt in options().items():
        rec = run_one(TAG, folder, name, opt, batch, real, compiled, cache, root=ROOT)
        records[name] = rec
        print(name, rec["weights"], flush=True)
    receipt(
        ROOT / "verified.json",
        {
            "package": digest(folder / "SHA256SUMS"),
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
            "batch": len(batch),
            "real": len(real),
            "rgb": rgb,
            "cases": records,
            "triton_cubin": compiled,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("audit", "bench"))
    main(p.parse_args().job)
