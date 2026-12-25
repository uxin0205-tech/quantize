"""Shorter backbone groups with the original four candidate codebooks frozen."""

import torch

from region_layout import read

from .data import digest
from .feedback import centered
from .fit import correct_bias
from .m04_data import TAG, prepare, receipt
from .m04_fit import Moments, mixture, original_weights
from .m04_groups import size
from .scale6_data import PREVIOUS, PTQ, ROOT, ScaleBank, identity
from .two_fit import encoded, solve


def verify_fit():
    r = read(ROOT / "fit.json")
    if r["source"] != identity() or r["bank"] != {
        p: digest(ROOT / "bank" / p / "ints.npz") for p in PTQ.values()
    }:
        raise ValueError("Different group calibration")
    return r


@torch.no_grad()
def main():
    if (ROOT / "finalists.json").exists():
        raise ValueError("Closed calibration")
    prepare()
    bank = ScaleBank()
    source = identity()
    books = read(PREVIOUS / "fit.json")["histograms"]["backbone"]["books"]
    weights = original_weights(bank)
    stats = Moments(bank)
    for cap in [16, 32]:
        methods = {"adapt2": PTQ[f"adapt{cap}"]}
        if cap == 16:
            methods["dense2"] = PTQ["dense16"]
        meta = {
            p: {"source": source, "cap": cap, "method": m} for m, p in methods.items()
        }
        if not all((bank.store / p).exists() for p in methods.values()):
            parts = {p: {} for p in methods.values()}
            records = {p: {} for p in methods.values()}
            for k, z in bank.matrices.items():
                if z != "backbone":
                    continue
                name = bank.entries[k]["name"]
                w = weights[name].detach().float().contiguous()
                d = size(w.shape, stats.meta["weights"][name]["span"], cap)
                bias = name.endswith(".weight") and name[:-6] + "bias" in weights
                raw, mu = mixture(stats.gather(k), "flat")
                H = centered(raw, mu, d, bias)
                result = solve(w, H, d, books)
                for m, p in methods.items():
                    q, mc, s, h, ids, r = result[m]
                    fields = encoded(m, q, mc, h, ids, books)
                    parts[p][k] = fields
                    if bias:
                        b, entry = correct_bias(
                            bank,
                            name,
                            weights,
                            w - (q * s).reshape_as(w),
                            mu.reshape(-1, d),
                            len(raw),
                            TAG,
                        )
                        parts[p][b] = entry
                    records[p][k] = {
                        **r,
                        "groups": mc.numel(),
                        "width": d,
                        "selector_bytes": fields["choice"].nbytes
                        if "choice" in fields
                        else 0,
                    }
                print(cap, name, d, w.numel() // d, flush=True)
            for p in methods.values():
                if (
                    len(records[p]) != 17
                    or sum(r["groups"] for r in records[p].values())
                    != {16: 452976, 32: 227088}[cap]
                ):
                    raise ValueError("Wrong number of backbone multipliers")
                if not (bank.store / p).exists():
                    bank.save(p, 2, parts[p], meta[p], records[p], regions=["backbone"])
        if any(bank.info(p)["recipe"] != meta[p] for p in methods.values()):
            raise ValueError("Different PTQ policy")
    receipt(
        ROOT / "fit.json",
        {"source": source, "bank": {p: bank.info(p)["sha256"] for p in PTQ.values()}},
    )
    print(verify_fit()["bank"])


if __name__ == "__main__":
    main()
