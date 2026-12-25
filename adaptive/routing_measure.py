"""Audit all ten rerouted and fixed models before timing their resident GPU weights."""

import argparse

import torch

from .m04_data import TAG
from .resident_measure import benchmark
from .routing_data import ROOT, labels
from .routing_package import bundle
from .twin_data import decoding
from .twin_measure import audit


def options():
    return {name: (name, k, None) for name, k in labels().items()}


@torch.inference_mode()
def main(job):
    runtime = bundle.stage()
    with decoding():
        if job == "audit":
            audit(runtime, root=ROOT, settings=options)
        else:
            benchmark(TAG, runtime, ROOT, opts=options(), root=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("audit", "bench"))
    main(p.parse_args().job)
