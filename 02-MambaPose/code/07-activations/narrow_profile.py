"""Measure both candidate headers on identical samples of the uncompressed Q13 path."""

import hashlib
from collections import defaultdict

import numpy as np
import torch

from .act_study import all_regions
from .m04_data import fit_crops, prepare, receipt
from .narrow_codec import MODES, Block
from .narrow_m04 import ZONES
from .narrow_probe import ROOT, Exact, PassThrough, compact, verified


class Sampler(PassThrough):
    def __init__(self, net, inventory):
        super().__init__(net, all_regions("switch"))
        self.inventory = inventory
        self.calls = 0
        self.rng = np.random.default_rng(1225)
        self.locations = hashlib.sha256()
        self.stash = defaultdict(list)

    def save(self, zone, key, x):
        site = self.inventory[self.calls % len(self.inventory)]
        self.calls += 1
        if (site["zone"], site["key"], site["shape"]) != (zone, key, list(x.shape[1:])):
            raise ValueError("Layer order changed")
        n, c = len(x), site["values"]
        groups = site["blocks"]
        # Up to 32 disjoint random tiles in each person and site, including partial tiles.
        width = min(32, groups)
        if width == groups:
            loc = np.broadcast_to(np.arange(groups), (n, width)).copy()
        else:
            # One per equal index stratum, without replacement.
            left = np.arange(width) * groups // width
            right = np.arange(1, width + 1) * groups // width
            loc = self.rng.integers(left, right, size=(n, width))
        self.locations.update(loc.tobytes())
        loc = torch.from_numpy(loc).cuda()
        last = (c - 32 * loc).clamp(1, 32)
        idx = loc[..., None] * 32 + torch.arange(32, device=x.device)
        values = (
            x.reshape(n, c)
            .gather(1, idx.clamp_max(c - 1).flatten(1))
            .reshape(n, width, 32)
        )
        self.stash[zone].append(
            (torch.where(idx < c, values, 0).flatten(0, 1), last.flatten())
        )
        return Exact(x)


def summarize(items):
    x = torch.cat([v[0] for v in items])
    valid = torch.cat([v[1] for v in items])
    hi, lo = x.long().abs().topk(2, dim=1).values.unbind(1)
    strata = {
        "all": hi >= 0,
        "isolated": hi > 2 * lo,
        "close": (hi > 0) & (4 * hi <= 5 * lo),
        "between": (hi <= 2 * lo) & (4 * hi > 5 * lo),
        "zero": hi == 0,
    }
    errors = {}
    special = {}
    for mode in MODES:
        t = Block(x, mode)
        errors[mode] = (t.restore().long() - x).square().sum(1)
        if mode in ("peak", "switch"):
            special[mode] = (t.codes == -128).any(1)
    if (errors["switch"] > errors["g16"]).any() or (
        errors["peak"] > errors["g32"]
    ).any():
        raise ValueError("Header selection increased error")
    energy = x.double().square().sum(1)
    stats = {}
    for name, mask in strata.items():
        d = {
            "blocks": int(mask.sum()),
            "values": int(valid[mask].sum()),
            "energy": float(energy[mask].sum()),
        }
        for mode, e in errors.items():
            d[mode] = {
                "sse": float(e[mask].double().sum()),
                "extracted": int(special[mode][mask].sum()) if mode in special else 0,
                "better_than_g16": int(((e < errors["g16"]) & mask).sum()),
                "worse_than_g16": int(((e > errors["g16"]) & mask).sum()),
            }
        stats[name] = d
    return stats


@torch.inference_mode()
def main():
    probe = verified()
    prepare()
    report = {"identity": probe["identity"]}
    ids = None
    for setting in ("plain", "aug"):
        crops, data = fit_crops(384, 1220, setting == "plain")
        if ids is not None and ids != data["ids"]:
            raise ValueError("Different people")
        ids = data["ids"]
        model = Sampler(compact(), probe["inventory"])
        for batch in crops:
            model(batch.cuda())
        if (
            model.calls != len(crops) * len(probe["inventory"])
            or model.counts[:, 0].any()
        ):
            raise ValueError("Sampling changed")
        stats = {z: summarize(model.stash[z]) for z in ZONES}
        report[setting] = {
            "statistics": stats,
            "locations": model.locations.hexdigest(),
            "images": data["images"],
            "input": data["input_sha256"],
        }
        print(
            setting,
            [
                (z, r["all"]["blocks"], r["all"]["switch"]["extracted"])
                for z, r in stats.items()
            ],
            flush=True,
        )
        del model
    if report["aug"]["locations"] != report["plain"]["locations"]:
        raise ValueError("Misaligned groups")
    receipt(ROOT / "profile.json", report)


if __name__ == "__main__":
    main()
