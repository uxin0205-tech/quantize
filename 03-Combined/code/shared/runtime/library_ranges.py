"""Test shifted A4 scales in the strict runtime against independent CPU rounding."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def check(root):
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    sys.path.insert(0, str(root.resolve()))
    import activation_ranges as strict
    import torch

    from .act_range_check import replay

    if Path(strict.__file__).resolve().parent != root.resolve():
        raise ValueError("Not testing the supplied library")
    spec = json.loads((root / "fixtures.json").read_text())
    names = sorted(
        {
            name
            for k, _ in spec["modes"].values()
            for name in k.split("_")
            if "4g" in name
        }
    )
    if not names or not any(n.endswith("r") for n in names):
        raise ValueError("No A4 refit found")
    rng = np.random.default_rng(1220)
    count = 0
    tests = 0
    for dtype in (np.int16, np.int32):
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        # Include ties around zero, isolated outliers and the input clipping boundaries.
        data = (
            np.concatenate(
                [
                    np.arange(-512, 513),
                    rng.integers(-4096, 4097, 1024),
                    rng.integers(low, high + 1, 1024),
                    [low, high, 0] * 31,
                    [*range(-67108868, -67108859), *range(67108859, 67108868)],
                ]
            )
            .clip(low, high)
            .astype(dtype)
        )
        for name in names:
            for g in (1, 2, 4, 8, 16):
                if g > strict.describe(name)[1]:
                    continue
                x = torch.from_numpy(data[: len(data) // g * g].reshape(-1, g)).cuda()
                replay(x, g, name, *strict.pack(x, g, name))
                count += x.numel()
                tests += 1
    print(json.dumps({"formats": names, "cases": tests, "values": count}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
