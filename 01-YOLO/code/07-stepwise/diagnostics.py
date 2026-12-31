"""Independent CPU readback of the integer banks. No candidate is selected here."""

import sys
from collections import defaultdict

import numpy as np
import torch
from adaptive.fit import Moments
from bitstorage import decode_groups
from final06.protocol import SYSTEM, read, sha, write
from final06.trim import EXPECTED
from integer_ops import fixed
from pack_model import fold_norms
from weight_grid import span

from .calibration import MOMENTS, LocalBank
from .design import BITS, OUT, TRITS, Z, alias


def load(bank):
    sys.path.insert(0, str(SYSTEM / "yolo_part"))
    from compact import load_compact, release_checkpoint

    _, path, digest = release_checkpoint("s16")
    model = load_compact(path, device="cpu").eval().requires_grad_(False)
    if (
        digest != bank.header["release_or_addon_sha256"]
        or fold_norms(model) != bank.header["folded_bn"]
    ):
        raise ValueError("Unexpected fused source model")
    return dict(model.named_parameters())


def energy(moments, key, n):
    # Mean per-input square, before centring. The diagnostic deliberately drops
    # cross terms. It describes calibration data, not task accuracy or full Hessian loss.
    out = {}
    for view in ("global", "roi"):
        matrices = []
        for a in moments.data.values():
            name = key + "_" + view + "_H"
            diag = a[name].diagonal(axis1=1, axis2=2)
            p = a[name + "_e"].reshape(-1, 1).astype(int)
            groups = a[key + "_groups"].item()
            matrices.append(np.ldexp(diag.astype(np.float64), -p))
        grid = np.mean(matrices, axis=0)
        if np.any(grid < 0) or not np.isfinite(grid).all():
            raise ValueError(("Input statistics", key))
        d = grid.shape[1]
        out[view] = grid.reshape(groups, 1, -1, d)
        if n % grid.size:
            raise ValueError("Incompatible moment dimensions")
    return out


def weighted(sq, grid):
    return float(np.sum(sq.reshape(grid.shape[0], -1, *grid.shape[2:]) * grid))


def sample(bank, named, moments):
    src, hist, stats = {}, defaultdict(lambda: np.zeros(41, dtype=np.int64)), {}
    for key, z in bank.matrices.items():
        name = bank.entries[key]["name"]
        x = named[name].detach()
        d = span(x, name, "s16")
        w = x.numpy().astype(np.float64)
        # Only class zero is kept on the deployed detector. Compare fitting errors on
        # the original tensors first. Report all diagnostics for retained rows only.
        sel = w[:1] if name in EXPECTED else w
        blocks = sel.reshape(-1, d)
        den = np.maximum(np.max(np.abs(blocks), axis=1, keepdims=True), 1e-30)
        hist[z] += np.histogram(blocks / den, bins=41, range=(-1, 1))[0]
        squares = sel**2
        norms = np.sqrt(squares.reshape(len(sel), -1).mean(axis=1))
        active = norms > 0
        e = energy(moments, key, sel.size)
        top = max(1, int(np.ceil(sel.size / 100)))
        stats[name] = dict(
            zone=z,
            n=sel.size,
            group_span=d,
            channels=len(sel),
            source_zeros=int(np.sum(sel == 0)),
            active_channels=int(active.sum()),
            p05_rms=float(np.quantile(norms[active], 0.05)) if active.any() else 0,
            p95_rms=float(np.quantile(norms[active], 0.95)) if active.any() else 0,
            top_energy=float(np.partition(squares.ravel(), -top)[-top:].sum()),
            energy=float(squares.sum()),
            **{v + "_energy": weighted(squares, g) for v, g in e.items()},
        )
        src[key] = (w, active, e)
    return src, stats, {k: v.tolist() for k, v in hist.items()}


def audit(m, bank, src):
    arrays = bank.data(alias(m))
    diag = read(bank.store / alias(m) / "diagnostics.json") if m != "w8" else None
    results = {}
    for key in bank.matrices:
        name = bank.entries[key]["name"]
        w, active, energies = src[key]
        decoded = decode_groups(arrays[key], w.size)
        if m in TRITS and not np.isin(decoded["grid"], [-1, 0, 1]).all():
            raise ValueError("Ternary decoder")
        integers, bits = fixed(decoded, w.shape)
        reconstructed = np.ldexp(integers.astype(np.float64), -bits)
        delta = (w - reconstructed) ** 2
        if diag is not None:
            reference = diag[name]
            if not np.isclose(reference["sse"], delta.sum(), rtol=3e-4, atol=1e-9):
                raise ValueError(
                    (name, m, "Readback SSE", delta.sum(), reference["sse"])
                )
        codes = decoded["grid"].reshape(w.shape)
        if name in EXPECTED:
            codes, delta = codes[:1], delta[:1]
        empty = ~np.any(codes.reshape(len(codes), -1), axis=1)
        results[name] = dict(
            zeros=int(np.sum(codes == 0)),
            positive=int(np.sum(codes > 0)),
            erased=int(np.sum(active & empty)),
            sse=float(delta.sum()),
            **{v + "_sse": weighted(delta, g) for v, g in energies.items()},
        )
    return results


def main():
    torch.set_num_threads(1)
    bank = LocalBank()
    named = load(bank)
    src, stats, hist = sample(bank, named, Moments(MOMENTS))
    if len(stats) != 153 or any(
        sum(hist[z]) != sum(s["n"] for s in stats.values() if s["zone"] == z) for z in Z
    ):
        raise ValueError("Layer inventory")
    receipt = {
        "calibration": sha(OUT / "calibration.json"),
        "source": stats,
        "hist": hist,
        "methods": {},
    }
    for m in BITS:
        result = audit(m, bank, src)
        receipt["methods"][m] = result
        print(
            m,
            "lost output channels",
            *(
                sum(r["erased"] for k, r in result.items() if stats[k]["zone"] == z)
                for z in Z
            ),
            flush=True,
        )
        if m != "w8":
            bank.cache.pop(alias(m), None)
    write(OUT / "diagnostics.json", receipt)


if __name__ == "__main__":
    main()
