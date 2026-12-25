"""Independent scalar-grid, stream and direct packed-product checks for M04."""

from collections import Counter

import numpy as np
import torch

from infer import IntegersOnly, example, network
from infer import digest as output_digest
from region_layout import read

from .data import study
from .m04_data import receipt
from .packed_activations import METHODS, install, pack, spec
from .selection import verify_ledgers


def scalar(x, width, fmt):
    """Independent NumPy integer rounding with explicit tie correction."""
    bits, extra, flip = spec(fmt)
    bound = (1 << (bits - 1)) - 1
    rows = x.astype(np.int64).reshape(-1, width).clip(-67108863, 67108863)
    mx = np.abs(rows).max(1, keepdims=True)

    def quantize(a, s):
        magnitude = np.abs(a)
        rounded = (2 * magnitude + s) // (2 * s)
        correction = (2 * magnitude == (2 * rounded - 1) * s) & (rounded % 2 == 1)
        return np.sign(a) * np.minimum(rounded - correction, bound)

    step = ((mx + bound - 1) // bound).clip(1, 32767)
    idx = quantize(rows, step)
    if extra:
        alt = ((mx + extra // 2) // extra).clip(1, 32767)
        direction = (
            np.where(rows.max(1, keepdims=True) + rows.min(1, keepdims=True) > 0, -1, 1)
            if flip
            else 1
        )
        cand = quantize(rows * direction, alt)
        alt *= direction
        improve = np.abs(rows + alt * extra) < np.abs(rows - alt * cand)
        decoded = np.where(improve, -extra, cand)
        choose = ((rows - alt * decoded) ** 2).sum(1, keepdims=True) < (
            (rows - step * idx) ** 2
        ).sum(1, keepdims=True)
        step = np.where(choose, alt, step)
        idx = np.where(choose, np.where(improve, -bound - 1, cand), idx)
    reconstructed = np.where(idx == -bound - 1, -extra, idx)
    return idx.flatten(), step.flatten(), reconstructed.astype(np.int8).reshape(x.shape)


def unpack(data, size, bits):
    stream = np.unpackbits(data.view(np.uint8).ravel(), bitorder="little")
    if stream[size * bits :].any():
        raise ValueError("Nonzero activation padding")
    raw = stream[: size * bits].reshape(-1, bits).astype(np.int32) @ (
        1 << np.arange(bits)
    )
    return np.where(raw >= (1 << (bits - 1)), raw - (1 << bits), raw)


def replay(x, width, fmt, code, scales):
    bits = spec(fmt)[0]
    expected = (x.numel() + 3) // 4 * (bits // 2) if bits != 8 else x.numel()
    if code.numel() != expected or scales.numel() * width != x.numel():
        raise ValueError(
            ("Packed shape", width, fmt, x.shape, code.shape, scales.shape)
        )
    if scales.dtype != torch.int16 or code.dtype != (
        torch.int8 if bits == 8 else torch.uint8
    ):
        raise TypeError("Operand types")
    actual = unpack(code.cpu().numpy(), x.numel(), bits)
    idx, step, expanded = scalar(x.cpu().numpy(), width, fmt)
    for k, a, b in (
        ("code", actual, idx),
        ("scale", scales.cpu().numpy().ravel(), step),
    ):
        if not np.array_equal(a, b):
            i = int(np.flatnonzero(a != b)[0])
            raise ValueError((fmt, width, x.shape, k, i, a[i], b[i]))
    return torch.from_numpy(expanded).to(x.device)


def codec():
    rng = np.random.default_rng(1220)
    total = Counter()
    for bits in (4, 6):
        for family in METHODS:
            fmt = family + str(bits)
            for width in (1, 2, 4, 8, 16):
                extreme = np.array(
                    [
                        0,
                        1,
                        -1,
                        7,
                        -8,
                        -32,
                        32767,
                        -32768,
                        2147483647,
                        -2147483648,
                        1 << 22,
                    ]
                )
                small = np.arange(-400, 401)
                values = np.concatenate(
                    [small, extreme, rng.integers(-250000, 250001, size=2111)]
                )
                # One partial final vector, plus signed endpoints, ties and high steps.
                size = (len(values) // width) * width
                x = (
                    torch.from_numpy(values[:size].astype(np.int32))
                    .reshape(-1, width)
                    .cuda()
                )
                replay(x, width, fmt, *pack(x, width, fmt))
                short = x[:19].short()
                replay(short, width, fmt, *pack(short, width, fmt))
                total[fmt] += x.numel() + short.numel()
    print("Independent scalar values", sum(total.values()), flush=True)
    return dict(total)


class Crosscheck:
    def __init__(self):
        self.names = set()
        self.counters = Counter()
        self.sizes = {}
        self.max_e = 0

    def __call__(self, layer, x, buf, steps, y):
        q = replay(x, layer.op.g, layer.fmt, buf, steps)
        standard = layer.op.codes(q, steps)
        if standard.dtype != y.dtype or not torch.equal(standard, y):
            raise ValueError(("Packed product differs", layer.name, layer.fmt, x.shape))
        self.names.add(layer.name)
        self.counters.update(
            input_values=x.numel(),
            scale_count=steps.numel(),
            packed_bytes=buf.nbytes,
            product_outputs=y.numel(),
            calls=1,
        )
        zone = self.sizes.setdefault(layer.zone, Counter())
        zone.update(
            input_values=x.numel(),
            scale_count=steps.numel(),
            packed_bytes=buf.nbytes,
            product_outputs=y.numel(),
            calls=1,
        )
        self.max_e = max(self.max_e, buf.nbytes + steps.nbytes)


@torch.inference_mode()
def main():
    root = study("m04")
    key = verify_ledgers("m04")["chosen"]["compact"]["key"]
    folder = root / "packed" / key
    fixture = read(folder / "fixture.json")
    doc = {
        "key": key,
        "payload": fixture["payload_sha256"],
        "codec": codec(),
        "cases": {},
    }
    inp = example("m04")
    for label in ["a8", "std4", "std6", "peak4", "peak6", "near4_neg6_far4_full6"]:
        fmt = label if "_" in label else "_".join([label] * 4)
        audit = Crosscheck()
        _, model = network(folder)
        install(model, fmt, audit)
        with IntegersOnly() as guard:
            outputs = model(inp)
        if len(audit.names) != 63 or audit.counters["calls"] != 78:
            raise ValueError(("Missing matrices", len(audit.names), audit.counters))
        sha = output_digest(outputs)
        if label == "a8" and sha != fixture["output_sha256"]:
            raise ValueError("Original A8 changed")
        row = {
            "zones": audit.sizes,
            "total": audit.counters,
            "largest_operand_bytes": audit.max_e,
            "matches": len(audit.names),
            "output": sha,
            "types": sorted(guard.types),
            "scans": model.counts.tolist(),
        }
        doc["cases"][fmt] = row
        print(fmt, audit.counters, row["scans"], flush=True)
    receipt(root / "activation" / "verified.json", doc)


if __name__ == "__main__":
    main()
