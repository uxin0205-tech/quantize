"""Per-row improvements first with the original group, then its two children."""

import torch

from region_layout import read

from .feedback import centered
from .fit import correct_bias
from .m04_data import TAG, prepare, receipt
from .m04_fit import Moments, mixture, original_weights
from .scale6_nested import Nested
from .twin_data import PREVIOUS, ROOT, TwinBank, identity
from .two_data import ZONES, TwoBank

TARGETS = ("same2", "half2")


def fit_record(bank):
    return {
        "identity": identity(),
        "hashes": {k: bank.info(k)["sha256"] for k in TARGETS},
    }


def verified(bank):
    doc = fit_record(bank)
    if doc != read(ROOT / "fit.json"):
        raise ValueError("Changed parent calibration")
    for k in TARGETS:
        bank.data(k)
    return doc


def profile(w, H, d, fields, tables, split):
    fit = Nested(w, H, d, fields, tables)
    state = fit.improve("proposal", fit.base) if split else fit.base
    refined = fit.improve("feedback", state)
    return fit.export(refined, tables)


@torch.no_grad()
def main():
    prepare()
    bank = TwinBank()
    if (ROOT / "fit.json").exists():
        print(verified(bank))
        return
    src = identity()
    parent = TwoBank().data("adapt2")
    hist = read(PREVIOUS / "fit.json")["histograms"]
    stats = Moments(bank)
    weights = original_weights(bank)
    data = {k: {} for k in TARGETS}
    diag = {k: {} for k in TARGETS}
    for k, z in bank.matrices.items():
        if z not in ZONES:
            continue
        name = bank.entries[k]["name"]
        w = weights[name].detach().float().contiguous()
        d = stats.meta["weights"][name]["span"]
        taps = w.shape[-1] ** 2 if w.ndim == 4 else 1
        split = d % (taps * 2) == 0
        has_bias = name.endswith(".weight") and name[:-6] + "bias" in weights
        raw, mu = mixture(stats.gather(k), "flat")
        H = centered(raw, mu, d, has_bias)
        books = hist[z]["books"]
        for method in TARGETS:
            if method == "same2":
                fields, err, info = profile(w, H, d, parent[k], books, False)
                h = d
            elif split:
                h = d // 2
                fields, err, info = profile(w, H, h, data["same2"][k], books, True)
            else:
                info = {
                    **info,
                    "parent": info["final"],
                    "improved": 0,
                    "scale_updates": 0,
                    "selector_updates": 0,
                    "grid_updates": 0,
                    "worst_increase": 0,
                }
            data[method][k] = fields
            if has_bias:
                b, values = correct_bias(
                    bank,
                    name,
                    weights,
                    err.reshape_as(w),
                    mu.reshape(-1, h),
                    len(raw),
                    TAG,
                )
                data[method][b] = values
            diag[method][k] = {
                **info,
                "region": z,
                "original": d,
                "width": h,
                "pairs": split,
                "groups": len(fields["mult"]),
            }
        print(name, d, h, *(round(diag[m][k]["final"], 6) for m in TARGETS), flush=True)
    for m in TARGETS:
        recipe = {**src, "mode": m, "from": "adapt2" if m == "same2" else "same2"}
        if not (bank.store / m).exists():
            bank.save(m, 2, data[m], recipe, diag[m], regions=list(ZONES))
        if bank.info(m)["recipe"] != recipe:
            raise ValueError("Changed grouping recipe")
    receipt(ROOT / "fit.json", fit_record(bank))
    print(verified(bank))


if __name__ == "__main__":
    main()
