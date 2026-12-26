"""Bit checks for selected integer operators. GPU is the default, never silently fall back."""

import argparse
import hashlib
from pathlib import Path

import torch

from e1_decode import decode

EXPECTED = {
    "s16": "7f7ae94a12046ebcee671311d29211154ff0c8563f18c3feb77bbe810165abc4",
    "mlp": "6dddc229d77c5df04015338301a269d9ff8ab1ae8421e9465ea940d86b157558",
    "scan": "644b4d454d40a7da74eeb712e846964ac0c45a9916de1ffae5f7b1d382287ebb",
}
FILES = {
    "s16-int.bin": "d45eca0ee8e2bb458b2fe284e4b89cb2f6f0b085e2691fbecca3b501c0186a97",
    "m04-mlp-int.bin": "1b0866ea0cb6bfca3e538b5a61c52c33031a5f991170a387cc956f9b0b8aeaac",
    "e1-int.bin": "5190a6867e1466539307e55adcf6f79ef3a3ef2ae21d30e9a9c3f0394616ae23",
}


def load(root, name, device):
    data = bytearray((root / name).read_bytes())
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected integer fixture {name}")
    return torch.frombuffer(data, dtype=torch.int8).to(device)


def verify(name, *values):
    digest = hashlib.sha256()
    for x in values:
        if x.dtype not in (torch.int8, torch.int16):
            raise TypeError(x.dtype)
        digest.update(x.contiguous().cpu().numpy().tobytes())
    if digest.hexdigest() != EXPECTED[name]:
        raise RuntimeError(f"{name} mismatch {digest.hexdigest()}")
    print(f"{name} bit-exact {digest.hexdigest()}", flush=True)


def rne(x, divisor):
    q = torch.div(x, divisor, rounding_mode="floor")
    twice = (x - q * divisor) * 2
    up = (twice > divisor) | ((twice == divisor) & ((q & 1) == 1))
    return q + up.int()


def shift(x, src, dst):
    return rne(x, 1 << (src - dst)) if src >= dst else x << (dst - src)


def fixture(device):
    q = torch.arange(17 * 256, device=device, dtype=torch.int32).view(17, 256)
    i = torch.arange(17, device=device, dtype=torch.int32)
    return ((q * 37 + 17) % 256 - 128).char(), (i + 1).char(), (i % 11 - 5).char()


def dense(data, inputs, rows, cols, frac_in, frac_out):
    fw, fb = data[:2].tolist()
    m = data[2 : 2 + rows].int()
    b = data[2 + rows : 2 + 2 * rows].int()
    w = data[2 + 2 * rows :].view(rows, cols).int()
    x, mult, z = inputs
    a = x.int() - z.int()[:, None]
    acc = (a[:, None, :] * w[None, :, :]).sum(-1, dtype=torch.int32)
    common = fw + frac_in - 7
    raw = rne(acc * m, 128) * mult.int()[:, None] + shift(b, fb, common)
    return shift(raw, common, frac_out)


def encode(x):
    lo = x.amin(-1).clamp_max(0)
    hi = x.amax(-1).clamp_min(0)
    step = rne(hi - lo, 255).clamp(1, 127)
    # One larger integer step covers any rounding gap in the initial interval.
    # Recheck to prevent silent saturation if the input distribution changes.
    for _ in range(2):
        overflow = rne(hi, step) - rne(lo, step) > 255
        step = (step + overflow.int()).clamp_max(127)
    z = (-rne(lo, step) - 128).clamp(-128, 127)
    q = rne(x, step[:, None]) + z[:, None]
    return q.clamp(-128, 127).char(), step.char(), z.char()


def reader(data):
    fj, _, fh, fo = data[:4].tolist()
    stop = 4 + 2 + 224 * 258
    hidden = encode(
        dense(data[4:stop], fixture(data.device), 224, 256, fj, fh).clamp_min(0)
    )
    out = encode(dense(data[stop:], hidden, 24, 224, fh, fo))
    verify("mlp", *hidden, *out)


def detector(data):
    pred = dense(data[:260], fixture(data.device), 1, 256, 10, 8)
    edges = [
        0,
        40,
        80,
        160,
        320,
        640,
        1280,
        2560,
        4800,
        8000,
        8800,
        12800,
        16000,
        19200,
        22400,
        25600,
        28800,
        30400,
        32000,
    ]
    raw = torch.arange(32001, device=data.device, dtype=torch.int32)
    codes = torch.empty_like(raw, dtype=torch.int8)
    start = -128
    for lo, hi, bins in zip(edges[:-1], edges[1:], data[260:].tolist(), strict=True):
        part = slice(lo, hi + int(hi == 32000))
        val = (raw[part] - lo) * bins // (hi - lo)
        codes[part] = (start + val.clamp_max(bins - 1)).char()
        start += bins
    x = torch.arange(-128, 128, device=data.device, dtype=torch.int32)
    u = x.abs()
    activations = []
    for scale in (8, 16, 32, 64):
        raw = 228 * u.square()
        for cut, a, b, c in [
            (1, 92, 272, -136),
            (2, -22, 728, -592),
            (4, -5, 592, -320),
        ]:
            poly = a * u.square() + (b * u + c * scale) * scale
            raw = torch.where(u >= cut * scale, poly, raw)
        y = rne(raw + 512 * x * scale, 1024 * scale)
        activations.append(torch.where(u >= 8 * scale, x.clamp_min(0), y).char())
    verify("s16", codes, torch.cat(activations), pred.short())


def scan(curves, positions, inc, repeat_first):
    prefix = inc.cumsum(1, dtype=torch.int32)
    span = prefix.amax(1).clamp_min(0) - prefix.amin(1).clamp_max(0)
    shifts = torch.zeros_like(span)
    for i in range(1, 8):
        shifts += ((span << i) <= 32767).int()
    width = curves.shape[1]
    x = positions.int() * width
    k = (x // 255).clamp_max(width - 1)
    f = x - k * 255
    right = curves.gather(1, k.long()).int()
    left = curves.gather(1, (k - 1).clamp_min(0).long()).int()
    if not repeat_first:
        left = torch.where(k == 0, 16384, left)
    alpha = left + 16384 + ((right - left) * f + 127) // 255
    state = torch.zeros_like(span, dtype=torch.int16)
    outputs = []
    for a, b in zip(alpha.unbind(1), inc.unbind(1), strict=True):
        h = ((state.int() * a + 16384) >> 15) + (b.int() << shifts)
        state = h.short()
        outputs.append(state)
    return torch.stack(outputs, dim=1), shifts.char()


def transition(data):
    result = []
    for j, curves in enumerate(decode(data)):
        c = torch.arange(curves.shape[0], device=data.device, dtype=torch.int32)[
            :, None
        ]
        t = torch.arange(48 if j == 3 else 192, device=data.device, dtype=torch.int32)
        pos = torch.where(c % 4 != 0, (37 * c + 71 * t) & 255, 0)
        inc = torch.where(
            c % 4 != 0,
            ((17 * c + 19 * t + 13) & 255) - 128,
            torch.where(c % 8 != 0, -128, 127),
        )
        states, shifts = scan(curves, pos.byte(), inc.char(), j == 0)
        result.extend([curves, states, shifts])
    verify("scan", *result)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("s16", "m04"))
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. No GPU test was run.")
        print(torch.cuda.get_device_name(), flush=True)
    if args.model == "s16":
        detector(load(args.folder, "s16-int.bin", args.device))
    else:
        reader(load(args.folder, "m04-mlp-int.bin", args.device))
        transition(load(args.folder, "e1-int.bin", args.device))


if __name__ == "__main__":
    main()
