"""Diagnose which conditional A8 input distributions benefit from one extra code."""

import hashlib
from collections import Counter, defaultdict

import numpy as np
import torch

from region_formal import load

from .act_check import scalar
from .act_study import BASE, ROOT, reference
from .data import study
from .m04_data import TAG, fit_crops, prepare, receipt
from .packed_activations import METHODS, REGIONS, install, spec


class Samples:
    """One random whole group in each block of 128, at paired locations."""

    def __init__(self):
        self.groups = defaultdict(list)
        self.names = set()
        self.sampler = np.random.default_rng(1220)
        self.location = hashlib.sha256()
        self.total = Counter()
        self.calls = 0

    def __call__(self, layer, x, code, scales, y):
        width = layer.op.g
        raw = x.reshape(-1, width)
        rows = len(raw)
        ids = np.arange(0, rows, 128, dtype=np.int64)
        ids += self.sampler.integers(0, np.minimum(128, rows - ids))
        self.location.update(ids.tobytes())
        idx = torch.from_numpy(ids).to(x.device)
        self.groups[layer.zone, width].append(raw.index_select(0, idx))
        self.total[layer.zone] += rows
        self.names.add(layer.name)
        self.calls += 1


def measure(x, method):
    width = x.shape[1]
    idx, step, decoded = scalar(x, width, method)
    loss = np.square(x.astype(np.int64) - decoded.astype(np.int64) * step[:, None]).sum(
        1
    )
    bit = spec(method)[0]
    extra = (idx.reshape(x.shape) == -(1 << (bit - 1))).any(1)
    return {
        "loss": loss,
        "outer": extra,
        "negative_step": step < 0,
        "scale_ceiling": np.abs(step) == 32767,
    }


def strata(x):
    peak = np.abs(x.astype(np.int64))
    if x.shape[1] == 1:
        return {"single": np.ones(len(x), dtype=bool)}
    last = np.partition(peak, -2, axis=1)[:, -2:]
    hi, second = last[:, 1], last[:, 0]
    groups = {
        "zero": hi == 0,
        "close": (hi > 0) & (4 * hi <= 5 * second),
        "middle": (4 * hi > 5 * second) & (hi <= 2 * second),
        "isolated": hi > 2 * second,
    }
    if not (np.stack(list(groups.values())).sum(0) == 1).all():
        raise ValueError("Strata overlap")
    return groups


def metrics(samples):
    report = {}
    for (z, g), chunks in sorted(samples.groups.items()):
        totals = report.setdefault(z, {})
        x = torch.cat(chunks).cpu().numpy()
        if np.abs(x.astype(np.int64)).max() >= (1 << 22):
            raise ArithmeticError("Split this batch before aggregating integer energy")
        for begin in range(0, len(x), 32768):
            block = x[begin : begin + 32768]
            levels = {"all": np.ones(len(block), dtype=bool), **strata(block)}
            power = (block.astype(np.int64) ** 2).sum(1)
            for label, mask in levels.items():
                section = totals.setdefault(
                    label, {"groups": 0, "values": 0, "energy": 0, "methods": {}}
                )
                section["groups"] += int(mask.sum())
                section["values"] += int(mask.sum()) * g
                section["energy"] += int(power[mask].sum())
            for bit in (4, 6):
                standard = measure(block, f"std{bit}")
                for family in METHODS:
                    name = family + str(bit)
                    item = standard.copy() if family == "std" else measure(block, name)
                    if (item["loss"] > standard["loss"]).any():
                        raise ArithmeticError(("Lost ordinary fallback", z, g, name))
                    item["improved"] = item["loss"] < standard["loss"]
                    for label, mask in levels.items():
                        summ = totals[label]["methods"].setdefault(name, Counter())
                        for field, y in item.items():
                            summ[field] += int(y[mask].sum())
    if set(report) != set(REGIONS):
        raise ValueError("Missing region")
    return report


@torch.inference_mode()
def main():
    prepare()
    identity, _ = reference()
    report = {"identity": identity}
    source = {}
    for mode in ("plain", "aug"):
        crops, data = fit_crops(384, 1220, mode == "plain")
        observer = Samples()
        model = install(load(TAG, identity["key"], study(TAG)), BASE, observer)
        for pixels in crops:
            model(pixels.cuda())
        if (
            len(observer.names) != 63
            or observer.calls != len(crops) * 78
            or model.counts[:, 0].any()
        ):
            raise ValueError("Incomplete conditional feature collection")
        source[mode] = observer
        report[mode] = {
            "total": dict(observer.total),
            "location": observer.location.hexdigest(),
            "images": data["images"],
            "input_sha256": data["input_sha256"],
        }
        print("Observed", mode, observer.total, flush=True)
        del model
    if report["aug"]["location"] != report["plain"]["location"]:
        raise ValueError("Sampling mismatch")
    for mode, observer in source.items():
        report[mode]["statistics"] = metrics(observer)
        print("Profiled", mode, flush=True)
    receipt(ROOT / "profile.json", report)


if __name__ == "__main__":
    main()
