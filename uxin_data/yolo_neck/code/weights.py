"""Read back the on-disk integer weights. Measure errors against the same folded S16."""

import hashlib
import os
import sys

import numpy as np
from plan import (
    BASE,
    ENGINE,
    ORIGIN,
    TERNARY,
    WORK,
    bank_path,
    code,
    digest,
    read,
    settings,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(ENGINE))
from bitstorage import decode_groups
from experiment import StudyBank
from final06.protocol import write
from integer_ops import fixed
from stepwise.diagnostics import load
from weight_grid import span


def audit(bank, named, zone, name, prior):
    fields = bank.data(name)
    diagnostic = read(bank_path(name) / "diagnostics.json") if name != "w8" else {}
    by_layer = {}
    state = hashlib.sha256()
    for k, z in bank.owners.items():
        if z != zone or k not in fields:
            continue
        state.update(k.encode())
        if k not in bank.matrices:
            for key, value in sorted(fields[k].items()):
                state.update(key.encode())
                state.update(value.tobytes())
            continue
        layer = bank.entries[k]["name"]
        w = named[layer].detach().numpy().astype(np.float64)
        data = decode_groups(fields[k], w.size)
        nums, frac = fixed(data, w.shape)
        approx = np.ldexp(nums.astype(np.float64), -frac)
        state.update(approx.tobytes())
        sse = float(np.square(w - approx).sum())
        energy = float(np.square(w).sum())
        if layer in diagnostic:
            assert np.isclose(diagnostic[layer]["sse"], sse, rtol=3e-4, atol=1e-9), (
                name,
                layer,
            )
        if name.startswith("v") or name == "w8":
            ref = prior["methods"][name.removeprefix("v")][layer]
            assert np.isclose(sse, ref["sse"], rtol=1e-10, atol=1e-10)
        active = np.any(w.reshape(len(w), -1) != 0, axis=1)
        empty = ~np.any(approx.reshape(len(w), -1) != 0, axis=1)
        by_layer[layer] = dict(
            relative_rmse=(sse / energy) ** 0.5,
            lost_channels=int((active & empty).sum()),
        )
    assert len(by_layer) == {"backbone": 54, "neck": 42}[zone]
    return dict(
        decoded_sha256=state.hexdigest(),
        median_relative_rmse=float(
            np.median([r["relative_rmse"] for r in by_layer.values()])
        ),
        lost_channels=sum(r["lost_channels"] for r in by_layer.values()),
        by_layer=by_layer,
    )


def main():
    bank = StudyBank()
    named = load(bank)
    prior = read(ORIGIN / "diagnostics.json")
    assert prior["calibration"] == digest(ORIGIN / "calibration.json")
    for zone in BASE:
        source = []
        for k, z in bank.matrices.items():
            if z != zone:
                continue
            layer = bank.entries[k]["name"]
            w = named[layer].detach()
            arr = np.abs(w.numpy().reshape(-1, span(w, layer, "s16")))
            source.append(
                (arr / arr.max(axis=1, keepdims=True).clip(min=1e-30)).ravel()
            )
        normalized = np.concatenate(source)
        assert len(normalized) == bank.counts[zone]
        origin = dict(
            weights=len(normalized),
            fraction_under_1_8=float(np.mean(normalized < 1 / 8)),
            fraction_under_1_64=float(np.mean(normalized < 1 / 64)),
        )
        ternary = TERNARY if zone == "neck" else ("aware", "trif")
        names = ["w8"] + [
            code(zone, m, b) for m, b in settings(zone) + [(t, 3) for t in ternary]
        ]
        result = {name: audit(bank, named, zone, name, prior) for name in names}
        write(
            WORK / f"{zone}-weights.json",
            dict(source=origin, methods=result),
            mutable=True,
        )
        print(zone, origin)


if __name__ == "__main__":
    main()
