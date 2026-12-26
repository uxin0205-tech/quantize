"""Check all two-bit product outputs and trace the inference kernels in the standalone build."""

import argparse

import numpy as np
import torch
import triton
import triton.language as tl

from .data import digest
from .m04_data import TAG, receipt
from .precision import scenarios
from .resident_measure import benchmark, real_batch, run_one
from .two_check import BOOKS
from .two_data import ROOT, decoding, labels
from .two_device import attach, decode_groups, read_weight
from .two_fit import encoded
from .two_package import stage


@triton.jit
def _extract2(Q, OUT, LENGTH, WG, BOOK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w = read_weight(Q, i, i < LENGTH, 2, BOOK, WG, LENGTH)
    tl.store(OUT + i, w, i < LENGTH)


def extract(q, length):
    out = torch.empty(length, device="cuda", dtype=torch.int8)
    _extract2[(triton.cdiv(length, 512),)](q.q, out, length, q.wg, q.wbook, 512)
    side = (q.mul.numel() * (q.wbook.bit_length() - 1) + 7) // 8
    return out, q.wbook * 4, side


def tails():
    from types import SimpleNamespace

    rng = np.random.default_rng(1229)
    sizes = 0
    for m, n in (("zero2", 1), ("flip2", 2), ("adapt2", 4)):
        table = np.array([BOOKS[name]["values"] for name in "ZRDH"[:n]], np.int8)
        for d in (1, 3, 4, 7, 16, 27, 64):
            for rows in (1, 2, 5, 9, 13):
                shape = (3, rows, d)
                index = rng.integers(0, 4, size=shape)
                choice = rng.integers(0, n, size=shape[:2])
                raw = table[choice[:, :, None], index]
                mult = torch.ones(3 * rows, dtype=torch.int8)
                values = encoded(
                    m,
                    torch.from_numpy(raw.reshape(-1, d)),
                    mult,
                    8,
                    choice.reshape(-1),
                    BOOKS,
                )
                grid = decode_groups(values, raw.size)
                for j in range(3):
                    op = SimpleNamespace()
                    attach(op, grid, shape, j)
                    actual, head, side = extract(op, rows * d)
                    if op.q.numel() != head + side + (
                        rows * d + 3
                    ) // 4 or not np.array_equal(
                        actual.cpu().numpy(), raw[j].reshape(-1)
                    ):
                        raise ValueError(("Wrong unpacked direction", n, d, rows, j))
                    sizes += rows * d
    return sizes


def options():
    return {name: (name, k, None) for name, k in labels().items()}


def audit(folder):
    n = tails()
    print("Checked selectors and tails", n, flush=True)
    compiled, cache, records = {}, {}, {}
    real, rgb = real_batch(TAG)
    batch = scenarios(TAG)
    for name, option in options().items():
        row = run_one(
            TAG,
            folder,
            name,
            option,
            batch,
            real,
            compiled,
            cache,
            root=ROOT,
            decode_extra=extract,
        )
        records[name] = row
        print(
            "Verified",
            name,
            row["weights"],
            row["probe"]["product_outputs"],
            flush=True,
        )
    receipt(
        ROOT / "verified.json",
        {
            "package": digest(folder / "SHA256SUMS"),
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
            "tails": n,
            "batch": len(batch),
            "real": len(real),
            "rgb": rgb,
            "cases": records,
            "triton_cubin": compiled,
        },
    )


@torch.inference_mode()
def main(mode):
    runtime = stage()
    with decoding():
        if mode == "audit":
            audit(runtime)
        elif mode == "tails":
            print(tails())
        else:
            benchmark(TAG, runtime, ROOT, opts=options(), root=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", "bench", "tails"))
    main(p.parse_args().mode)
