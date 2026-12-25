"""Temporal correlation of SS2D projection errors on the deployed E-1 operator."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import triton

from infer import network
from m04_integer import U, _scan_inputs, magnitude
from region_layout import read, source, write

from .data import digest
from .feedback import centered, refine
from .grids import decode, encode
from .m04_data import TAG, fit_crops, prepare
from .m04_fit import Moments, mixture, original_weights
from .m04_trace import Capture
from .storage import Bank
from .survey import as_fixed, unpack


def response(x, delta, b, c, skip, bias, curves, softplus, _diag, *, idx, y, verify):
    """Exact sampled integer states, conditional input slopes and temporal Gram."""
    batch, g, l, d = x.shape
    offsets = idx[:, :, None, :].expand(-1, -1, l, -1)

    def gather(t):
        return t.gather(3, offsets)

    def inputs(dx, bb):
        alpha = torch.empty_like(x, dtype=torch.int16)
        inc = torch.empty_like(x, dtype=torch.int64)
        _scan_inputs[(triton.cdiv(x.numel(), 512),)](
            x,
            dx.contiguous(),
            bb.contiguous(),
            bias,
            curves,
            softplus,
            alpha,
            inc,
            x.numel(),
            g,
            d,
            l,
            curves.shape[-1],
            512,
        )
        return gather(alpha).int() + 16384, gather(inc)

    a, inc = inputs(delta, b)
    prefix = inc.cumsum(2)
    limit = prefix.amax(2).clamp_min(0) - prefix.amin(2).clamp_max(0)
    e = (magnitude(limit // 32000) + 1).long()[:, :, None, :]
    inc_q = ((inc >> (e - 1).clamp_min(0)) + (e > 0).long()) >> (e > 0).long()
    h = torch.zeros_like(inc[:, :, 0])
    states = []
    for t in range(l):
        h = (((h * a[:, :, t] + 16384) >> 15) + inc_q[:, :, t]).clamp(-32768, 32767)
        states.append(h)
    fixed = torch.stack(states, 2) << e
    add = skip.view(1, g, d).expand(batch, -1, -1).gather(2, idx)
    exact = (
        ((fixed * c[..., None] + 524288) >> 20)
        + ((gather(x).long() * add[:, :, None] + 4096) >> 13)
    ).clamp(-2147483647, 2147483647)
    if not torch.equal(gather(y), exact):
        raise ValueError(("Incorrect state replay", (gather(y) - exact).abs().amax()))
    hist = fixed.float() / (1 << 20)
    prev = torch.nn.functional.pad(hist[:, :, :-1], (0, 0, 1, 0))
    above, plus = inputs(delta + U // 32, b)
    below, minus = inputs(delta - U // 32, b)
    slope_dt = (above - below).float() * (16 / 32768) * prev + (
        plus - minus
    ).float() * (16 / (1 << 20))
    slope_b = inputs(delta, torch.full_like(b, U))[1].float() / (1 << 20)
    # M[s,t] = product(a[k], k=s+1..t), no division by tiny products.
    a = a.float().transpose(-1, -2) / 32768
    mask = torch.ones((l, l), dtype=torch.bool, device=x.device).triu(1)
    prop = torch.where(mask, a[..., None, :], 1.0).cumprod(-1).triu()
    v = prop * (c.float() / U)[:, :, None, None, :]
    kernel = v @ v.transpose(-1, -2)
    if verify:
        # Directly check against the reverse recursion, including zero gates.
        co = (c[0, 0].double() / U).square()
        gate = a[0, 0, 0].double()
        r = co.clone()
        for t in range(l - 2, -1, -1):
            r[t] += gate[t + 1].square() * r[t + 1]
        index = torch.arange(l, device=x.device)
        mat = r[torch.maximum(index[:, None], index[None, :])]
        direct = mat * (prop[0, 0, 0] + prop[0, 0, 0].T - torch.eye(l, device=x.device))
        torch.testing.assert_close(
            kernel[0, 0, 0].double(), direct, rtol=2e-5, atol=1e-6
        )

    def scale(slope):
        s = slope.transpose(-1, -2)
        return kernel * s[..., None, :] * s[..., None]

    return scale(slope_dt), scale(slope_b), hist.square().sum(-1)


def matrix(x, metric):
    # x = [batch,directions,time,features]
    z = x.transpose(0, 1).flatten(1, 2)
    u = (metric @ x).transpose(0, 1).flatten(1, 2)
    return z.transpose(1, 2) @ u


def dt_weights(orig):
    result = []
    for _proj, layer in orig[3]:
        m = layer.mul.float().view(-1, 1)
        delta = layer.q.float() * torch.where(m < 0, -m, 16 * m) * (2.0**-layer.shift)
        result.append(delta.reshape(layer.n, -1).square().sum(-1))
    return torch.stack(result)


class Temporal:
    def __init__(self, net, bank, sample):
        self.net = net
        self.bank = bank
        self.sample = sample
        self.perm = {}
        self.energy = {}
        self.results = defaultdict(dict)
        self.visits = {}
        self.offset = 0
        rng = torch.Generator(device="cuda").manual_seed(1220)
        for key, orig in net.scans.items():
            v = dt_weights(orig)
            self.energy[key] = v
            self.perm[key] = torch.stack(
                [torch.randperm(v.size(1), device="cuda", generator=rng) for _ in v]
            )
            self.visits[key] = np.zeros(v.shape, np.int32)
        self.path = list(net.scans)
        self.checked = 0

    def begin(self, trace):
        self.trace = trace
        self.index = 0

    def hook(self, *args):
        from m04_integer import scan

        y = scan(*args)
        key = self.path[self.index]
        self.index += 1
        batch, g, l, d = y.shape
        ids = (
            torch.arange(batch * self.sample, device=y.device)
            + self.offset * self.sample
        ) % d
        if batch * self.sample > d or d % self.sample:
            raise ValueError("Sampling geometry")
        idx = self.perm[key][:, ids].reshape(g, batch, self.sample).transpose(0, 1)
        kt, kb, h2 = response(*args, idx=idx, y=y, verify=self.offset == 0)
        self.checked += idx.numel() * l
        x_name = key + ".x_proj_weight"
        d_name = key + ".dt_projs_weight"
        rows = self.trace.rows
        x = torch.stack([v.x[0] for v in rows[x_name]], 1).float() / U
        z = torch.stack([v.x[0] for v in rows[d_name]], 1).float() / U
        energy = self.energy[key][None].expand(batch, -1, -1).gather(2, idx)
        kr = (kt * energy[..., None, None]).sum(2)
        kb = kb.sum(2)
        kc = torch.diag_embed(h2)
        x_key = self.bank.names[x_name]
        d_key = self.bank.names[d_name]
        address = idx.transpose(0, 1).reshape(g, -1).cpu().numpy()
        ix = np.arange(g)[:, None], address
        self.visits[key][ix] += 1
        for kind in ("diag", "time"):

            def kernel(k, kind=kind):
                return (
                    torch.diag_embed(k.diagonal(dim1=-2, dim2=-1))
                    if kind == "diag"
                    else k
                )

            metrics = torch.stack([matrix(x, kernel(k)) for k in (kr, kb, kc)], 1)
            cache = self.results[x_key]
            if kind in cache:
                cache[kind] += metrics
            else:
                cache[kind] = metrics
            scaled = kernel(kt) @ z[:, :, None]
            delta = z.transpose(-1, -2)[:, :, None] @ scaled
            rank = z.size(-1)
            if kind not in self.results[d_key]:
                self.results[d_key][kind] = np.zeros((g, d, rank, rank), np.float32)
            self.results[d_key][kind][ix] += (
                delta.transpose(0, 1).reshape(g, -1, rank, rank).cpu().numpy()
            )
        return y

    def dump(self):
        data = {}
        error = 0
        for key, mapping in self.results.items():
            for kind, v in mapping.items():
                if not torch.is_tensor(v):
                    v = torch.from_numpy(v).cuda()
                name = key + "_" + kind
                data[name], data[name + "_e"], err = as_fixed(v.flatten(0, 1))
                error = max(error, err)
        return data, error


@torch.no_grad()
def collect(sample=24):
    prepare()
    bank = Bank(TAG)
    target = bank.root / "temporal"
    if target.exists() or (bank.root / "locked.json").exists():
        raise FileExistsError(target)
    net = network(source(TAG))[1]
    oracle = Temporal(net, bank, sample)
    hashes = {}
    for plain in (False, True):
        crops, record = fit_crops(384, 1220, plain)
        hashes[record["mode"]] = record["input_sha256"]
        net.run_scan = oracle.hook
        with Capture(net, bank, sensitivity=False, regions=["ss2d"]) as trace:
            for i, batch in enumerate(crops):
                for rgb in batch.split(8):
                    oracle.begin(trace)
                    trace.run(rgb.cuda())
                    if oracle.index != 4:
                        raise ValueError("Missing scans")
                    oracle.offset += len(rgb)
                if i % 4 == 0 or i + 1 == len(crops):
                    print(
                        oracle.offset,
                        "checked",
                        oracle.checked,
                        "peak",
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
        del net.run_scan
    counts = {k: int(v.min()) for k, v in oracle.visits.items()}
    if (
        any(np.ptp(v) != 0 for v in oracle.visits.values())
        or not min(counts.values())
        or int(net.counts[:, 0].sum())
        or len(oracle.results) != 8
    ):
        raise ValueError("Unbalanced channel sample or saturated states")
    data, err = oracle.dump()
    with TemporaryDirectory(dir=bank.root) as tmp:
        dest = Path(tmp) / "temporal"
        dest.mkdir()
        np.savez(dest / "moments.npz", **data)
        meta = {
            "crops": oracle.offset,
            "checked_outputs": oracle.checked,
            "max_relative_error": err,
            "visits": counts,
            "channels_per_crop": sample,
            "inputs": hashes,
            "scans": net.counts.tolist(),
            "teacher": bank.hashes["w8"],
            "sha256": digest(dest / "moments.npz"),
        }
        write(dest / "summary.json", meta)
        dest.rename(target)
        print(meta, flush=True)


# Fraction of the objective supplied by the measured scan sensitivity.
BLENDS = {
    "u": ("diag", 0.0),
    "d": ("diag", 0.7),
    "s": ("time", 0.7),
    "m": ("time", 0.95),
    "o": ("time", 0.35),
}


def blend(base, shape, fraction, d):
    level = base.diagonal(dim1=-2, dim2=-1).sum(-1)
    denom = shape.diagonal(dim1=-2, dim2=-1).sum(-1)
    scale = (level / denom.clamp_min(1e-20))[:, None, None]
    weighted = torch.where((denom > 1e-20)[:, None, None], shape * scale, base)
    H = centered((1 - fraction) * base + fraction * weighted, None, d, False)
    if not torch.isfinite(H).all() or (H.diagonal(dim1=-2, dim2=-1) <= 0).any():
        raise ValueError("Temporal metric")
    return H


def update(w, initial, base, gram, frac, bits):
    q, steps, shift = decode(initial, w)
    g, r, c = w.shape
    d = q.shape[-1]
    weight = q.reshape(g, r, c)
    scales = steps.reshape(g, r, -1)
    table = initial.get("alphabet")
    parts = []
    details = []
    if len(gram) == 3 * g:
        metric = gram.reshape(g, 3, c, c)
        groups = [
            (sl, blend(base, metric[:, i], frac, d))
            for i, sl in enumerate((slice(0, -2), slice(-2, -1), slice(-1, None)))
        ]
    else:
        if len(gram) != g * r:
            raise ValueError("Channel mismatch")
        groups = [(slice(None), blend(base.repeat_interleave(r, 0), gram, frac, d))]
    for sl, H in groups:
        x = w[:, sl].contiguous()
        codes = weight[:, sl].reshape(-1, d)
        steps = scales[:, sl].reshape(-1, 1)
        q, m, _, _, rec = refine(x, codes, steps, shift, H, bits, table)
        parts.append((q.reshape(g, -1, c), m.reshape(g, -1, c // d)))
        details.append(rec)
    updated = torch.cat([q for q, m in parts], 1).reshape(-1, d)
    multiplier = torch.cat([m for q, m in parts], 1).reshape(-1)
    return encode(updated, multiplier, shift, w, bits, table), details


@torch.no_grad()
def fit(bits):
    from archive import setup_env

    setup_env(TAG)
    bank = Bank(TAG)
    if (bank.root / "locked.json").exists():
        raise ValueError("Locked")
    stats = Moments(bank)
    directory = bank.root / "temporal"
    meta = read(directory / "summary.json")
    if (
        meta["inputs"] != {k: v["input_sha256"] for k, v in stats.meta["data"].items()}
        or meta["teacher"] != bank.hashes["w8"]
        or digest(directory / "moments.npz") != meta["sha256"]
    ):
        raise ValueError("Temporal cache mismatch")
    with np.load(directory / "moments.npz", allow_pickle=False) as a:
        temporal = dict(a)
    named = original_weights(bank)
    for b in bits:
        origin = "t" + str(b)
        source_data = {
            k: v for k, v in bank.data(origin).items() if bank.owners[k] == "ss2d"
        }
        for prefix, (kind, fraction) in BLENDS.items():
            label = prefix + str(b)
            if (bank.store / label).exists():
                continue
            values = source_data.copy()
            diag = {}
            for k, entry in source_data.items():
                name = bank.entries[k]["name"]
                if not name.endswith((".x_proj_weight", ".dt_projs_weight")):
                    continue
                raw, _ = mixture(stats.gather(k), "flat")
                view = unpack(temporal, k + "_" + kind)
                updated, logs = update(
                    named[name].float().contiguous(), entry, raw, view, fraction, b
                )
                values[k] = updated
                diag[k] = logs
            if len(diag) != 8:
                raise ValueError("Incomplete temporal calibration")
            recipe = {
                "parent": origin,
                "kernel": kind,
                "fraction": fraction,
                "source": meta["sha256"],
                "sweeps": 2,
                "ridge": 0.1,
            }
            bank.save(label, b, values, recipe, diag, regions=["ss2d"])
            print(
                "SS2D",
                label,
                sum(t["changed"] for v in diag.values() for t in v),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["collect", "fit"])
    p.add_argument("bits", type=int, choices=range(3, 8), nargs="*")
    args = p.parse_args()
    if args.task == "collect":
        collect()
    elif args.bits:
        fit(args.bits)
    else:
        p.error("Expected at least one bit width")
