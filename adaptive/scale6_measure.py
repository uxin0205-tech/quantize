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
from .scale6_codec import decode_groups
from .scale6_data import ROOT, decoding
from .scale6_design import labels
from .scale6_device import attach, read_pair
from .scale6_package import bundle
from .scale6_snap import LEGAL, pack_byte


@triton.jit
def _extract(Q, MULT, OUT, SCALE, N, WG, BOOK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w, s = read_pair(Q, MULT, i, i < N, 2, BOOK, WG, N)
    tl.store(OUT + i, w, i < N)
    tl.store(SCALE + i // WG, s, (i < N) & (i % WG == 0))


def extract(op, n):
    out = torch.empty(n, dtype=torch.int8, device="cuda")
    mult = torch.empty_like(op.mul)
    _extract[(triton.cdiv(n, 512),)](op.q, op.mul, out, mult, n, op.wg, op.wbook, 512)
    palette = op.wbook == 64
    table = 80 if palette else op.wbook * 4
    side = 0 if palette else (op.mul.numel() * (op.wbook.bit_length() - 1) + 7) // 8
    return out, table, side, mult


def test():
    rng = np.random.default_rng(1232)
    n = 0
    for width, rows in ((1, 256), (7, 259), (9, 513), (16, 271), (18, 257), (27, 261)):
        word = np.arange(rows).astype(np.uint8)
        levels = np.array(
            [
                [-126, -53, 0, 89],
                [-89, 0, 53, 126],
                [-126, -31, 31, 126],
                [-126, -36, 36, 126],
            ],
            dtype=np.int8,
        )
        idx = rng.integers(4, size=(rows, width), dtype=np.uint8)
        fields = {
            "codec": np.array([98], np.int8),
            "alphabet": levels.flatten(),
            "choice": pack(word >> 6, 2),
            "stream": pack(idx, 2),
            "shift": np.array([12], np.int8),
            "mult": np.ones(rows, np.int8),
        }
        full = pack_byte(
            fields, np.sort(rng.choice(LEGAL, 64, replace=False)), word % 64
        )
        decoded = decode_groups(full, idx.size)
        op = SimpleNamespace()
        attach(op, full, idx.shape, None)
        w, table, side, m = extract(op, idx.size)
        if (
            (table, side) != (80, 0)
            or not np.array_equal(m.cpu().numpy(), decoded["mult"])
            or not np.array_equal(w.cpu().numpy(), decoded["grid"].flatten())
        ):
            raise ValueError(("Incorrect joint metadata at tail", width, rows))
        n += idx.size
    return n


def options():
    return {k: (k, v, None) for k, v in labels().items()}


def audit(folder):
    n = test()
    print("Joint byte combinations", n, flush=True)
    compiled, cache, records = {}, {}, {}
    real, rgb = real_batch(TAG)
    batch = scenarios(TAG)
    for name, option in options().items():
        rec = run_one(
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
        records[name] = rec
        print("Verified", name, rec["weights"], flush=True)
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
