"""Validate every packed multiplier and every M04 product against expanded CPU decoding."""

import argparse
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl

from bitstorage import pack

from .data import digest
from .m04_data import TAG, receipt
from .precision import scenarios
from .resident_measure import benchmark, real_batch, run_one
from .scale6_snap import LEGAL
from .twin_codec import decode_groups
from .twin_data import ROOT, decoding, labels
from .twin_device import attach, read_pair
from .twin_package import bundle
from .twin_quant import encode_pair


@triton.jit
def _extract(Q, MULT, OUT, SCALE, N, WG, BOOK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w, s = read_pair(Q, MULT, i, i < N, 2, BOOK, WG, N)
    tl.store(OUT + i, w, i < N)
    tl.store(SCALE + i // WG, s, (i < N) & (i % WG == 0))


def extract(op, n):
    out = torch.empty(n, device="cuda", dtype=torch.int8)
    mult = torch.empty(n // op.wg, device="cuda", dtype=torch.int8)
    _extract[(triton.cdiv(n, 512),)](op.q, op.mul, out, mult, n, op.wg, op.wbook, 512)
    table = 144 if op.wbook == 128 else op.wbook * 4
    side = (op.mul.numel() + 3) // 4
    return out, table, side, mult


def test():
    rng = np.random.default_rng(1234)
    n = 0
    for paths, pairs, width in (
        (1, 256, 1),
        (2, 7, 3),
        (4, 17, 8),
        (1, 513, 16),
        (1, 259, 9),
        (4, 262, 5),
    ):
        size = pairs * paths
        tab = np.array(
            [
                [-126, -53, 0, 89],
                [-89, 0, 53, 126],
                [-126, -31, 31, 126],
                [-126, -36, 36, 126],
            ],
            dtype=np.int8,
        )
        idx = rng.integers(4, size=(2 * size, width), dtype=np.uint8)
        fields = {
            "codec": np.array([98], np.int8),
            "alphabet": tab.flatten(),
            "choice": pack(rng.integers(4, size=2 * size, dtype=np.uint8), 2),
            "stream": pack(idx, 2),
            "shift": np.array([10], np.int8),
            "mult": np.ones(2 * size, np.int8),
        }
        raw = encode_pair(
            fields, rng.choice(LEGAL, (64, 2)), (np.arange(size) % 64).astype(np.uint8)
        )
        data = decode_groups(raw, idx.size)
        for j in range(paths):
            op = SimpleNamespace()
            attach(op, raw, (paths, pairs, 2 * width), j)
            grid, book, side, mult = extract(op, 2 * pairs * width)
            if (
                (book, side) != (144, (pairs + 3) // 4)
                or not np.array_equal(
                    grid.cpu().numpy(), data["grid"].reshape(paths, -1)[j]
                )
                or not np.array_equal(
                    mult.cpu().numpy(), data["mult"].reshape(paths, -1)[j]
                )
            ):
                raise ValueError(("Incorrect paired direction", j, paths, pairs, width))
        n += idx.size
    return n


def options():
    return {k: (k, v, None) for k, v in labels().items()}


def audit(folder, *, root=ROOT, settings=options):
    n = test()
    print("Paired gain and direction combinations", n, flush=True)
    compiled, cache, records = {}, {}, {}
    real, rgb = real_batch(TAG)
    batch = scenarios(TAG)
    for name, option in settings().items():
        rec = run_one(
            TAG,
            folder,
            name,
            option,
            batch,
            real,
            compiled,
            cache,
            root=root,
            decode_extra=extract,
        )
        records[name] = rec
        print("Verified", name, rec["weights"], flush=True)
    receipt(
        root / "verified.json",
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
def main(job):
    if job == "tails":
        print("Checked", test())
        return
    runtime = bundle.stage()
    with decoding():
        if job == "audit":
            audit(runtime)
        else:
            benchmark(TAG, runtime, ROOT, opts=options(), root=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("audit", "tails", "bench"))
    main(p.parse_args().job)
