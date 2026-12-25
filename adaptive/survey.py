"""Spatial calibration, with paired global and label-proximal windows, for S16 only."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad

from archive import setup_env
from pack_model import fold_norms, release
from region_layout import inventory, region, write
from weight_grid import span

from .data import SEED, batches_for, digest, inputs_manifest, study


def as_fixed(x):
    """One exponent per moment block. The cache is an offline sufficient statistic."""
    v = x.abs().flatten(1).amax(1).clamp_min(1e-26)
    shifts = (28 - v.log2().ceil()).short()
    p = shifts.view(-1, *([1] * (x.ndim - 1))).int()
    q = torch.ldexp(x, p).round().int()
    if not torch.isfinite(x).all() or q.abs().max() > 2**29:
        raise ArithmeticError("Moment overflow")
    recon = torch.ldexp(q.float(), -p)
    e = float(((x - recon).abs().flatten(1).amax(1) / v).max())
    if e > 1e-7:
        raise ValueError(("Cache accuracy", e))
    return q.cpu().numpy(), shifts.cpu().numpy(), e


def unpack(cache, key):
    q = torch.from_numpy(cache[key]).cuda()
    p = torch.from_numpy(cache[key + "_e"]).cuda().int()
    return torch.ldexp(q.float(), -p.view(-1, *([1] * (q.ndim - 1))))


class Spatial:
    def __init__(self, seed, per_image=48, full=False):
        self.full = full
        self.n = per_image
        self.rng = np.random.default_rng(seed)
        self.data = {}
        self.calls = 0

    def begin(self, domain, size, objects):
        self.domain = domain
        self.size = size
        self.coords = {}
        self.calls += 1
        self.batch = len(objects)
        self.points = []
        for obj in objects:
            if not obj:
                raise ValueError(f"Unlabeled training sample in {domain}")
            balls = [r for r in obj if r[-1] == 0]
            picks = []
            for i in range(self.n):
                pool = balls if balls and i % 4 else obj
                picks.append(pool[int(self.rng.integers(len(pool)))][:4])
            self.points.append(picks)
        self.points = np.asarray(self.points)

    def positions(self, h, w, device):
        if (h, w) not in self.coords:
            H, W = self.size
            sy, sx = H / h, W / w
            bidx = np.repeat(np.arange(self.batch), self.n)
            u = self.rng.random((2, len(bidx)))
            gpos = np.stack((bidx, (u[0] * h).astype(int), (u[1] * w).astype(int)))
            x, y, boxw, boxh = self.points.reshape(-1, 4).T
            offsets = self.rng.normal(size=(2, len(bidx)))
            # At least a cell of context for a sub-stride target. With a mix of
            # ball and bat labels, devote three of four draws to the ball.
            x = x / sx + offsets[0] * np.maximum(0.85, boxw / sx * 0.23)
            y = y / sy + offsets[1] * np.maximum(0.85, boxh / sy * 0.23)
            local = np.stack(
                (
                    bidx,
                    np.clip(np.floor(y), 0, h - 1).astype(int),
                    np.clip(np.floor(x), 0, w - 1).astype(int),
                )
            )
            self.coords[h, w] = torch.from_numpy(
                np.concatenate((gpos, local), axis=1)
            ).to(device)
        return self.coords[h, w].unbind(0)

    def collect(self, name, layer, x):
        if layer.dilation != (1, 1) or layer.padding_mode != "zeros":
            raise ValueError(name)
        k, l = layer.kernel_size
        sy, sx = layer.stride
        py, px = layer.padding
        if py or px:
            x = pad(x, (px, px, py, py))
        windows = x.unfold(2, k, sy).unfold(3, l, sx)
        b, _, h, w = windows.shape[:4]
        if self.batch != b:
            raise ValueError(name)
        ix, iy, iz = self.positions(h, w, x.device)
        v = windows[ix, :, iy, iz]
        d = layer.weight[0].numel() if self.full else span(layer.weight, name, "s16")
        groups = layer.groups
        n = self.n * b
        v = (
            v.reshape(2, n, groups, -1, d)
            .permute(0, 2, 3, 1, 4)
            .reshape(2, -1, n, d)
            .float()
        )
        moments = v.transpose(-2, -1) @ v
        means = v.sum(-2)
        if name in self.data:
            item = self.data[name]
            item[0] += moments
            item[1] += means
            item[2] += n
        else:
            self.data[name] = [moments, means, n, groups]

    def dump(self, folder, domain, entries):
        arrays = {}
        worst = 0.0
        for name, (moments, sums, n, g) in self.data.items():
            if n != self.n * 128:
                raise ValueError((name, n))
            key = entries[name]["key"]
            for view, label in enumerate(("global", "roi")):
                for typ, tensor in (("H", moments[view]), ("mu", sums[view])):
                    k = key + "_" + label + "_" + typ
                    arrays[k], arrays[k + "_e"], err = as_fixed(tensor / n)
                    worst = max(err, worst)
            arrays[key + "_groups"] = np.asarray([g], np.int16)
        if set(self.data) != set(entries):
            raise ValueError(set(entries).symmetric_difference(self.data))
        path = folder / (domain + ".npz")
        np.savez(path, **arrays)
        self.data.clear()
        return {
            "name": domain,
            "blocks": len(entries),
            "max_relative_cache_error": worst,
            "sha256": digest(path),
            "file_bytes": path.stat().st_size,
        }


def weight_stats(named, entries):
    result = {}
    for name, e in entries.items():
        w = named[name].detach().float().cpu().numpy().astype(np.float64)
        d = span(named[name], name, "s16")
        r = w.reshape(-1, d)
        rms = np.sqrt((r * r).mean(axis=1)).clip(min=1e-16)
        score = np.abs(r) / rms[:, None]
        p = np.percentile(score, [50, 90, 99, 99.9])
        result[name] = {
            "count": w.size,
            "zone": region("s16", e),
            "span": d,
            "relative_magnitudes": p.tolist(),
            "kurtosis_about_zero": float((score**4).mean()),
            "abs_gt_3rms": int((score > 3).sum()),
            "abs_lt_025rms": int((score < 0.25).sum()),
            "zeros": int((r == 0).sum()),
            "rms_95_05": float(np.percentile(rms, 95) / np.percentile(rms, 5)),
        }
    return result


@torch.no_grad()
def main(seed):
    setup_env("s16")
    root = study("s16")
    dest = root / f"moments_{seed}"
    if dest.exists():
        raise FileExistsError(dest)
    sources, record = inputs_manifest(128, seed)
    torch.manual_seed(seed)
    net, sha, _ = release("s16")
    header, _, counts = inventory("s16")
    if (
        sha != header["release_or_addon_sha256"]
        or fold_norms(net) != header["folded_bn"]
    ):
        raise ValueError("Different S16 weights")
    entries = {e["name"]: e for e in header["entries"] if region("s16", e)}
    observer = Spatial(seed)
    weights = weight_stats(dict(net.named_parameters()), entries)
    hooks = []
    for path, layer in net.named_modules():
        name = path + ".weight"
        if name in entries:
            if not isinstance(layer, nn.Conv2d):
                raise ValueError(name)

            def collect(layer, args, name=name):
                observer.collect(name, layer, args[0])

            hooks.append(layer.register_forward_pre_hook(collect))
    if len(hooks) != 153 or sum(v["count"] for v in weights.values()) != sum(
        counts.values()
    ):
        raise ValueError("Coverage")
    print(
        "Collecting paired windows",
        sha[:12],
        len(hooks),
        torch.cuda.get_device_name(),
        flush=True,
    )
    with TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "cache"
        folder.mkdir()
        details = {}
        for domain, items in sources.items():
            sides = []
            for x, points, diameters in batches_for(domain, items):
                observer.begin(domain, x.shape[-2:], points)
                sides.extend(diameters)
                y = net(x.float() / 255, task="detect")["detect"]
                net.pose_head(list(y[1]["one2one"]["feats"]))
            stats = observer.dump(folder, domain, entries)
            stats.update(
                objects=len(sides),
                equivalent_side_px=np.percentile(sides, [10, 50, 90]).tolist(),
                under_12=int((np.asarray(sides) < 12).sum()),
            )
            details[domain] = stats
            print(domain, stats, flush=True)
        for h in hooks:
            h.remove()
        write(
            folder / "summary.json",
            {
                "weights": weights,
                "source": sha,
                "data": details,
                "n": observer.n,
                "input_hash": record["image_digest"],
                "seed": seed,
                "peak_memory": torch.cuda.max_memory_allocated(),
            },
        )
        folder.rename(dest)
        print("Wrote", dest, "memory", torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    main(p.parse_args().seed)
