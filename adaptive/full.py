"""S16 full-input covariance and feedback, reusing the original paired training windows."""

import argparse
from collections import defaultdict

import torch

from archive import setup_env
from pack_model import fold_norms, release
from weight_grid import span

from .data import SEED, batches_for, inputs_manifest, study
from .feedback import centered, refine
from .fit import Moments, correct_bias, mix
from .grids import decode, encode
from .storage import Bank
from .survey import Spatial

RECIPES = {
    "p": ("g", 0.0),
    "h": ("j", 0.5),
    "t": ("n", 0.5),
    "l": ("n", 0.0),
    "u": ("a", 0.5),
    "i": ("e", 0.5),
}


def collect(model, bank, items, seed):
    observer = Spatial(seed, full=True)
    handles = []
    for k in bank.matrices:
        name = bank.entries[k]["name"]
        layer = model.get_submodule(name[:-7])

        def hook(layer, args, name=name):
            observer.collect(name, layer, args[0])

        handles.append(layer.register_forward_pre_hook(hook))
    try:
        for domain, images in items.items():
            for pixels, points, _ in batches_for(domain, images):
                observer.begin(domain, pixels.shape[-2:], points)
                y = model(pixels.float() / 255, task="detect")["detect"]
                model.pose_head(list(y[1]["one2one"]["feats"]))
            print(
                "Collected full", domain, torch.cuda.max_memory_allocated(), flush=True
            )
    finally:
        for h in handles:
            h.remove()
    if len(observer.data) != len(bank.matrices):
        raise ValueError("Coverage")
    return observer.data


def profile(raw, alpha, has_bias, d):
    H, means, n, _ = raw
    mu = (means[0] * (1 - alpha) + means[1] * alpha) / n
    gram = (H[0] * (1 - alpha) + H[1] * alpha) / n
    return centered(gram, mu, d, has_bias), mu


def consistency(H, mu, views, d, alpha, center):
    kind = "global" if alpha == 0.0 else "mixed"
    target, means = mix(views, kind, center)
    k = H.size(-1) // d
    blocks = (
        H.reshape(H.shape[0], k, d, k, d)
        .diagonal(dim1=1, dim2=3)
        .permute(0, 3, 1, 2)
        .reshape(-1, d, d)
    )
    ratio = float((blocks - target).norm() / target.norm().clamp_min(1e-8))
    delta = float((mu.view_as(means) - means).norm() / means.norm().clamp_min(1e-8))
    if ratio > 1e-4 or delta > 1e-4:
        raise ValueError(("Different calibration statistics", ratio, delta))
    return max(ratio, delta)


@torch.no_grad()
def main(requests, seed):
    setup_env("s16")
    torch.manual_seed(seed)
    bank = Bank("s16")
    requests = list(dict.fromkeys(requests))
    todo = [m for m in requests if not (bank.store / m).is_dir()]
    if not todo:
        return
    for m in todo:
        if len(m) != 2 or m[0] not in RECIPES or m[1] not in "34567":
            raise ValueError(m)
        prior = RECIPES[m[0]][0] + m[1]
        if bank.info(prior)["recipe"]["seed"] != seed:
            raise ValueError("Changed seed")
        bank.data(prior)
    model, sha, _ = release("s16")
    if (
        sha != bank.header["release_or_addon_sha256"]
        or fold_norms(model) != bank.header["folded_bn"]
    ):
        raise ValueError("Different reference")
    items, manifest = inputs_manifest(128, seed)
    stats = Moments(study("s16") / f"moments_{seed}")
    if stats.report["input_hash"] != manifest["image_digest"]:
        raise ValueError("Changed inputs")
    data = collect(model, bank, items, seed)
    named = dict(model.named_parameters())
    values, records = defaultdict(dict), defaultdict(dict)
    worst = 0.0
    for index, key in enumerate(bank.matrices):
        name = bank.entries[key]["name"]
        w = named[name].detach().float().contiguous()
        d = span(w, name, "s16")
        center = name[:-6] + "bias" in named
        raw = data.pop(name)
        views, g = stats.gather(key)
        if raw[2] != 18432 or g != raw[3]:
            raise ValueError((name, raw[2], g))
        profiles = {}
        for alpha in sorted({RECIPES[m[0]][1] for m in todo}):
            H, mu = profile(raw, alpha, center, d)
            worst = max(worst, consistency(H, mu, views, d, alpha, center))
            profiles[alpha] = H, mu
        for m in todo:
            prefix, alpha = RECIPES[m[0]]
            bits = int(m[1])
            fields = bank.data(prefix + m[1])[key]
            table = fields.get("alphabet")
            q0, s0, shift = decode(fields, w)
            H, mu = profiles[alpha]
            q, mult, step, expo, details = refine(w, q0, s0, shift, H, bits, table)
            values[m][key] = encode(q, mult, expo, w, bits, table)
            if center:
                bias, a = correct_bias(
                    bank, name, named, w - (q * step).view_as(w), mu, g, "s16"
                )
                values[m][bias] = a
            records[m][name] = details
        if (index + 1) % 25 == 0:
            print("Updated", index + 1, name, worst, flush=True)
    for m in todo:
        prefix, alpha = RECIPES[m[0]]
        recipe = {
            "images": manifest["image_digest"],
            "parent": prefix + m[1],
            "localized": alpha,
            "full_feedback": 2,
            "inner": 8,
            "ridge": 0.1,
            "max_relative_block_discrepancy": worst,
            "seed": seed,
        }
        bank.save(m, int(m[1]), values[m], recipe, records[m])
        raw = sum(x["initial"] for x in records[m].values())
        final = sum(x["final"] for x in records[m].values())
        print(m, "gain", round(100 * (1 - final / raw), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("methods", nargs="+")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    main(a.methods, a.seed)
