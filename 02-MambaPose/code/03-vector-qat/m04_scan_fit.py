"""Calibrate integer scales of four SS2D branches against W8 at matched inputs."""

import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F

from integer_ops import recode
from region_fit import int_scale

from .dev import BASE
from .m04_adjoint import Link, WholeLink, history, inputs
from .m04_block import Pair, const
from .m04_data import TAG, fit_crops, prepare, receipt
from .m04_local import indices, ste
from .m04_readout import load
from .m04_trace import effective
from .storage import Bank

# (fit direction projections, use causal adjoint, fit output)
MODES = {
    "d": (True, False, False),
    "c": (True, True, False),
    "o": (False, False, True),
    "j": (True, True, True),
    "l": (True, False, True),
}
LR = 0.009
BOUND = 0.25
BATCH = 32


def grid(layer):
    mult = layer.mul.float().reshape(-1, 1)
    return torch.where(mult < 0, -mult / 16, mult) * 2.0 ** (4 - layer.shift)


def project(layer, raw, smooth, weight):
    a, s = recode(raw, layer.g)
    y = layer.codes(a, s)
    if not torch.is_grad_enabled():
        return const(y)
    values = effective(a, s, layer.g)
    x = const(values).grad if smooth is None else ste(values, smooth)
    return Pair(y, ste(y, F.linear(x, weight)))


def stack(pairs):
    return Pair(
        torch.stack([p.raw for p in pairs], 1), torch.stack([p.grad for p in pairs], 1)
    )


class Scan:
    def __init__(self, net, site, option):
        self.net = net
        self.site = site
        self.direction, self.causal, self.output = MODES[option]
        (
            self.index,
            self.order,
            self.rev,
            self.paths,
            self.skip,
            self.bias,
            self.curves,
        ) = net.scans[site]
        self.out = net.layers[site + ".out_proj"]
        self.layers = {
            ".x_proj_weight": [a for a, b in self.paths],
            ".dt_projs_weight": [b for a, b in self.paths],
            ".out_proj.weight": [self.out],
        }
        self.offset = {}
        self.initial = {}
        self.eligible = {}
        self.weights = {}
        self.verified = []
        self.counts = torch.zeros(2, device="cuda", dtype=torch.long)
        for name, group in self.layers.items():
            for layer in group:
                s = grid(layer)
                self.initial[layer] = s
                adjust = self.output if self.out is layer else self.direction
                if adjust:
                    self.offset[layer] = torch.nn.Parameter(torch.zeros_like(s))
                    self.eligible[name] = group
        if self.index == 0:
            mix = net.layers[site + ".phase_mixer"]
            self.phase = (mix.q.float() * grid(mix)).view(mix.c, 1, 3, 3)

    def install(self):
        self.weights = {}
        for layer, s in self.initial.items():
            if layer in self.offset:
                variable = s * (1 + self.offset[layer])
                code, s = int_scale(variable.detach(), layer.shift - 4)
                layer.mul.copy_(code.view_as(layer.mul))
                s = s + (variable - variable.detach())
            if torch.is_grad_enabled():
                self.weights[layer] = (layer.q.float() * s).view(layer.n, layer.c)
        for layer in self.initial:
            self.weights.setdefault(layer, None)

    @torch.no_grad()
    def restore(self):
        for layer, s in self.initial.items():
            code, _ = int_scale(s, layer.shift - 4)
            layer.mul.copy_(code.view_as(layer.mul))

    @torch.no_grad()
    def capture(self, bank, values):
        n = total = 0
        for suffix, group in self.eligible.items():
            key = bank.names[self.site + suffix]
            old = values[key]
            new = (
                torch.cat([layer.mul.flatten() for layer in group]).cpu().numpy().copy()
            )
            if new.shape != old["mult"].shape:
                raise ValueError("SS2D multiplier count changed")
            n += int((old["mult"] != new).sum())
            total += new.size
            values[key] = dict(old, mult=new)
        return n, total

    def forward(self, x, check=False):
        self.install()
        net = self.net
        z = net.act(
            self.site + ".act",
            net.affine(self.site + ".conv2d", net.affine(self.site + ".in_proj", x)),
        )
        return self.process(x, z, check)

    def process(self, x, z, check, upstream=None):
        net = self.net
        n, h, w, d = z.shape
        u = z.flatten(1, 2)[:, self.order].contiguous()
        branch = upstream.flatten(1, 2)[:, self.order] if upstream is not None else None
        deltas = []
        xs = []
        for i, (xp, dt) in enumerate(self.paths):
            proj = project(
                xp, u[:, i], None if branch is None else branch[:, i], self.weights[xp]
            )
            xs.append(proj)
            deltas.append(
                project(dt, proj.raw[..., :-2], proj.grad[..., :-2], self.weights[dt])
            )
        vals = stack(xs)
        delta = stack(deltas)
        b, c = vals.raw[..., -2].contiguous(), vals.raw[..., -1].contiguous()
        schedule = []

        def retain(s):
            schedule.append(s)
            return s

        y = net.run_scan(
            u,
            delta.raw,
            b,
            c,
            self.skip,
            self.bias,
            self.curves,
            net.sp,
            self.counts,
            schedule=retain,
        )
        if self.direction and (torch.is_grad_enabled() or check):
            history0 = history(
                u,
                delta.raw,
                b,
                c,
                self.skip,
                self.bias,
                self.curves,
                net.sp,
                schedule[0],
                y,
                self.verified if check else False,
            )
            args = (delta.grad, vals.grad[..., -2], vals.grad[..., -1], y, c)
            if branch is not None:
                from m04_integer import U

                unit = torch.full_like(u, U)
                du = inputs(unit, delta.raw, b, self.bias, self.curves, net.sp)[
                    1
                ].float() / (1 << 20)
                proxy = WholeLink.apply(
                    branch, *args, self.skip, du, self.causal, history0
                )
            else:
                proxy = Link.apply(*args, self.causal, history0)
        else:
            proxy = const(y).grad
        if self.index == 0:
            undo = self.order.flatten().argsort()
            a = y.flatten(1, 2)[:, undo].reshape(n, h, w, d)
            raw = net.affine(self.site + ".phase_mixer", a)
            if torch.is_grad_enabled():
                hidden = proxy.flatten(1, 2)[:, undo].reshape(n, h, w, d)
                if upstream is not None:
                    module = net.layers[self.site + ".phase_mixer"]
                    code, scale = recode(a, module.g)
                    hidden = ste(effective(code, scale, module.g), hidden)
                soft = F.conv2d(
                    hidden.permute(0, 3, 1, 2), self.phase, padding=1, groups=d
                )
                smooth = ste(raw, soft.permute(0, 2, 3, 1))
        else:

            def merge(t):
                return (t[:, 0, self.rev[0]] + t[:, 1, self.rev[1]]).reshape(n, h, w, d)

            raw = merge(y)
            if torch.is_grad_enabled():
                smooth = ste(raw, merge(proxy))
        name = self.site + ".out_norm"
        hard = net.norm(name, raw)
        normalized = None
        if torch.is_grad_enabled():
            gain = net.norms[name][0].float() / (1 << 20)
            normalized = ste(hard, F.layer_norm(smooth, (d,), weight=gain, eps=1e-5))
        out = project(self.out, hard, normalized, self.weights[self.out])
        if check and not torch.equal(out.raw, net.ss2d(self.site, x)):
            raise ValueError("Calibration output differs from actual SS2D")
        return out if upstream is not None else out.grad


@torch.no_grad()
def collect(net, teacher, crops):
    data = defaultdict(list)
    ss2d = net.ss2d

    def record(site, x):
        data[site].append((x, teacher.ss2d(site, x)))
        return ss2d(site, x)

    net.ss2d = record
    try:
        for batch in crops:
            net.backbone(batch.cuda())
    finally:
        del net.ss2d
    if (
        len(data) != 4
        or any(len(v) != len(crops) for v in data.values())
        or int(net.counts[:, 0].sum())
        or int(teacher.counts[:, 0].sum())
    ):
        raise ValueError("Invalid branch coverage")
    return {
        k: tuple(torch.cat(col) for col in zip(*batch, strict=True))
        for k, batch in data.items()
    }


def objective(y, target):
    return (y - target).square().flatten(1).mean(1) / target.square().flatten(1).mean(
        1
    ).clamp_min(1.0e-8)


def run(bank, values, model, x, y, partition, epochs, seed):
    fit, valid = partition
    rng = torch.Generator(device="cuda").manual_seed(seed)
    optimizer = torch.optim.Adam(
        list(model.offset.values()), lr=LR, eps=1.0e-10, foreach=False
    )
    curve = []
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            order = fit[torch.randperm(len(fit), device="cuda", generator=rng)]
            optimizer.param_groups[0]["lr"] = LR * (1 - 0.85 * (epoch - 1) / epochs)
            for j, idx in enumerate(order.split(BATCH)):
                optimizer.zero_grad(set_to_none=True)
                output = model.forward(x[idx], check=(j == 0 and epoch == 1))
                obj = objective(output, const(y[idx]).grad).mean()
                obj.backward()
                if j == 0 and any(p.grad is None for p in model.offset.values()):
                    raise ValueError("Missing scan gradient")
                optimizer.step()
                with torch.no_grad():
                    for p in model.offset.values():
                        p.clamp_(-BOUND, BOUND)
        with torch.no_grad():
            error = []
            for j, idx in enumerate(valid.split(BATCH)):
                output = model.forward(x[idx], check=j == 0 and epoch == 0)
                error.append(objective(output, const(y[idx]).grad))
            score = float(torch.cat(error).mean())
            if not 0 <= score < 1e5 or int(model.counts[0]):
                raise ValueError(
                    ("Invalid update or saturation", score, model.counts.tolist())
                )
            curve.append(score)
            if score < best:
                best = score
                snapshot = {
                    layer: p.detach().clone() for layer, p in model.offset.items()
                }
                chosen = epoch
    with torch.no_grad():
        for layer, p in model.offset.items():
            p.copy_(snapshot[layer])
        model.forward(x[:BATCH], check=True)
        n, total = model.capture(bank, values)
        model.restore()
    return {
        "epochs": curve,
        "retained": chosen,
        "changed": n,
        "eligible": total,
        "scan_statistics": model.counts.tolist(),
        "verified": model.verified,
    }


def train(bank, key, net, data, record, tag, opt, epochs):
    parent = key.split("_")[1]
    depth = bank.info(parent)["bits"]
    recipe = {
        "student": key,
        "parent": parent,
        "input": record["input_sha256"],
        "teacher": bank.hashes["w8"],
        "settings": list(MODES[opt]),
        "lr": LR,
        "epochs": epochs,
        "bound": BOUND,
        "seed": record["seed"],
    }
    if (bank.store / tag).exists():
        if bank.info(tag)["recipe"] != recipe:
            raise ValueError("Changed recipe")
        return
    partition = indices(record)
    details = {}
    values = {
        k: v for k, v in bank.components(key).items() if bank.owners.get(k) == "ss2d"
    }
    for site, (x, y) in data.items():
        model = Scan(net, site, opt)
        details[site] = run(
            bank, values, model, x, y, partition, epochs, record["seed"]
        )
        print(
            tag,
            site,
            details[site]["changed"],
            details[site]["epochs"][0],
            min(details[site]["epochs"]),
            flush=True,
        )
    if int(net.counts[:, 0].sum()):
        raise ValueError("SS2D saturation")
    bank.save(tag, depth, values, recipe, details, regions=["ss2d"])


def main(keys, job, options, n, seed, epochs):
    prepare()
    bank = Bank(TAG)
    if (
        (bank.root / "locked.json").exists()
        or not job.isalpha()
        or set(options) - set(MODES)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Invalid request")
    crops, record = fit_crops(n, seed, True)
    teacher = load(bank, BASE)
    results = {}
    for i, key in enumerate(keys):
        student = load(bank, key)
        data = collect(student, teacher, crops)
        cases = {}
        for opt in options:
            tag = job + str(i) + opt
            train(bank, key, student, data, record, tag, opt, epochs)
            ms = key.split("_")
            ms[1] = tag
            cases[opt] = "_".join(ms)
        results[key] = {"cases": cases}
        del data, student
    receipt(bank.root / f"scan_{job}.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="dcojl")
    p.add_argument("--n", type=int, default=768)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=1221)
    a = p.parse_args()
    main(a.keys, a.job, a.options, a.n, a.seed, a.epochs)
