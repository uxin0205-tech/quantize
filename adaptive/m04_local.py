"""Local M04 training with exact integer forward, frozen scales and proxy gradients."""

import argparse

import torch
import torch.nn.functional as F

from integer_ops import recode, rshift
from m04_integer import RD, P, U, interp

from .dev import BASE
from .grids import decode
from .m04_data import TAG, fit_crops, prepare, receipt
from .m04_readout import CELL, LAYERS, LOCAL, QUERY, fields, load
from .m04_trace import effective
from .storage import Bank

SELECT = (RD + "selector.0", RD + "selector.2")
# Use the same weight constraints and optimizer for all four treatments.
OPTIONS = {
    "v": (0.0, False, False),
    "d": (1.0, False, False),
    "m": (1.0, True, False),
    "s": (1.0, True, True),
}
STEP = 0.16
BOUND = 6


def ste(exact, smooth):
    # Parentheses ensure the surrogate contributes exactly zero to the value.
    return exact.float() / U + (smooth - smooth.detach())


class Reader:
    def __init__(self, net, bank, with_selector):
        self.net = net
        self.base = {}
        self.step = {}
        self.change = {}
        self.keys = {}
        source = fields(bank)
        for name in (*LAYERS, *SELECT):
            key = bank.names[name + ".weight"]
            layer = net.layers[name]
            q, scale, _ = decode(source[key], layer.q)
            if not torch.equal(q, layer.q):
                raise ValueError(("Reader differs from W8", name))
            self.base[name] = q.float()
            self.step[name] = scale
            self.keys[name] = key
            if name in LAYERS or with_selector:
                self.change[name] = torch.nn.Parameter(
                    torch.zeros_like(self.base[name])
                )

    def install(self, change):
        for name, base in self.base.items():
            q = base
            if name in change:
                q = q + change[name].detach().clamp(-BOUND, BOUND).round()
            self.net.layers[name].q.copy_(q.clamp(-127, 127).to(torch.int8))

    def values(self, bank):
        out = fields(bank)
        for name in self.change:
            k = self.keys[name]
            out[k] = dict(out[k], grid=self.net.layers[name].q.cpu().numpy().copy())
        return out

    def affine(self, name, integer, smooth=None):
        layer = self.net.layers[name]
        acts, scale = recode(integer, layer.g)
        y = layer.codes(acts, scale)
        if not torch.is_grad_enabled():
            return y, y.float() / U
        a = effective(acts, scale, layer.g)
        x = a.float() / U if smooth is None else ste(a, smooth)
        q = layer.q.float()
        if name in self.change:
            p = self.change[name]
            q = q + (p - p.detach())
        theta = (q * self.step[name]).view(layer.n, layer.c)
        return y, ste(y, F.linear(x, theta))

    def activate(self, integer, smooth, table, center, extra=0):
        lut = self.net.lut[table]
        exact = integer.clamp_min(0) + interp(integer, lut, center) + extra
        if not torch.is_grad_enabled():
            return exact, exact.float() / U
        pos = integer + center * 32
        i = (pos >> 5).clamp(0, lut.numel() - 2)
        slope = (lut[i + 1].float() - lut[i].float()) / 32
        slope = (
            slope * ((pos >= 0) & (pos < (lut.numel() - 1) * 32))
            + (integer > 0).float()
        )
        return exact, ste(exact, smooth * slope)

    def forward(self, x, memory):
        self.install(self.change)
        hidden = self.net.affine("model.student.local", x).clamp_min(0)
        q1, p1 = self.affine(QUERY, x)
        q2, p2 = self.affine(LOCAL, hidden)
        cells, v = self.affine(CELL, memory)
        return self.select(q1, p1, q2, p2, cells, v)

    def select(self, q1, p1, q2, p2, cells, v):
        product = rshift((q1 + q2).long()[:, :, None] * cells[:, None], P).int()
        q = p1 + p2
        proxy = q[:, :, None] * v[:, None]
        y, a = self.affine(SELECT[0], product, proxy)
        y, a = self.activate(y, a, RD + "selector.1", 2048)
        y, a = self.affine(SELECT[1], y, a)
        _, mass = self.activate(y[..., 0], a[..., 0], "mass_softplus", 4096, 2)
        return q, v, mass

    @torch.no_grad()
    def compare(self, x, memory):
        q, v, mass = self.forward(x, memory)
        net = self.net
        affine = net.affine
        observed = {}

        def observe(name, z):
            out = affine(name, z)
            if name in self.base:
                observed[name] = out
            return out

        net.affine = observe
        try:
            out = net.read(x, memory)
        finally:
            del net.affine
        last = observed[SELECT[1]][..., 0]
        target = last.clamp_min(0) + interp(last, net.lut["mass_softplus"], 4096) + 2
        for a, b in (
            (q * U, observed[QUERY] + observed[LOCAL]),
            (v * U, observed[CELL]),
            (mass * U, target),
            (mass.argmax(-1), out["selected"]),
        ):
            if not torch.equal(a, b):
                raise ValueError("Calibration and integer reader disagree")
        return q, v, mass, out["score"].float() / 32768


@torch.no_grad()
def features(net, crops):
    data = [net.transformer(net.backbone(x.cuda())) for x in crops]
    if int(net.counts[:, 0].sum()):
        raise ValueError("SS2D clip")
    return tuple(torch.cat(col) for col in zip(*data, strict=True))


@torch.no_grad()
def teacher(bank, crops):
    net = load(bank, BASE)
    reader = Reader(net, bank, False)
    x, m = features(net, crops)
    data = [reader.compare(a, b) for a, b in zip(x.split(64), m.split(64), strict=True)]
    q, v, mass, scores = (torch.cat(col) for col in zip(*data, strict=True))
    return (q, v, mass / mass.sum(-1, keepdim=True), scores)


def loss(output, ref, index, distill, weight):
    q, v, mass = output
    target, cell, prob, score = (t[index] for t in ref)
    z = (q - target).square().mean(-1) / target.square().mean().clamp_min(1e-12)
    s = (v - cell).square().mean() / cell.square().mean().clamp_min(1e-12)
    p = mass / mass.sum(-1, keepdim=True)
    kl = (prob * (prob.log() - p.log())).sum(-1)
    if weight:
        top = prob.topk(2, dim=-1).values
        coeff = 0.25 + score * (1 + 3 * (top[..., 1] / top[..., 0]).square())
        coeff = coeff / coeff.mean()
        z = z * coeff
        kl = kl * coeff
    return z.mean() + s + distill * kl.mean(), (
        mass.argmax(-1) != prob.argmax(-1)
    ).float().mean()


def indices(record):
    ids = record["image_ids"]
    used = set(ids[: len(ids) * 3 // 4])
    mask = torch.tensor([i in used for i in ids], device="cuda")
    fit = mask.nonzero().flatten()
    valid = (~mask).nonzero().flatten()
    if len(valid) < len(ids) // 5:
        raise ValueError("Insufficient holdback")
    return fit, valid


def train(bank, key, net, data, ref, record, tag, option, epochs):
    distill, weight, selector = OPTIONS[option]
    recipe = {
        "student": key,
        "parent": "w8",
        "input": record["input_sha256"],
        "teacher": bank.hashes["w8"],
        "epochs": epochs,
        "lr": STEP,
        "bound": BOUND,
        "seed": record["seed"],
        "objective": list(OPTIONS[option]),
    }
    if (bank.store / tag).exists():
        if bank.info(tag)["recipe"] != recipe:
            raise ValueError("Changed local QAT recipe")
        return
    fit, valid = indices(record)
    x, m = data
    rng = torch.Generator(device="cuda").manual_seed(record["seed"])
    reader = Reader(net, bank, selector)
    optimizer = torch.optim.Adam(list(reader.change.values()), lr=STEP, foreach=False)
    reader.compare(x[:32], m[:32])
    curve = []
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            order = fit[torch.randperm(len(fit), generator=rng, device="cuda")]
            for idx in order.split(64):
                optimizer.zero_grad(set_to_none=True)
                out = reader.forward(x[idx], m[idx])
                if len(curve) == 1 and idx[0] == order[0]:
                    actual = reader.compare(x[idx], m[idx])
                    if any(
                        not torch.equal(z, observed)
                        for z, observed in zip(out, actual[:3], strict=True)
                    ):
                        raise ValueError("Nonzero straight-through value")
                objective, _ = loss(out, ref, idx, distill, weight)
                objective.backward()
                optimizer.step()
                with torch.no_grad():
                    for change in reader.change.values():
                        change.clamp_(-BOUND, BOUND)
        with torch.no_grad():
            metrics = []
            for idx in valid.split(64):
                out = reader.forward(x[idx], m[idx])
                metrics.append(
                    torch.stack(loss(out, ref, idx, distill, weight)) * len(idx)
                )
            value, rate = (torch.stack(metrics).sum(0) / len(valid)).tolist()
            if not (0 <= value < 1e5 and 0 <= rate <= 1):
                raise ValueError("Invalid QAT objective")
            curve.append(
                {"epoch": epoch, "objective": value, "changed_cells_fraction": rate}
            )
            if value < best:
                best = value
                snapshot = {n: p.detach().clone() for n, p in reader.change.items()}
                chosen = epoch
    with torch.no_grad():
        for n, p in reader.change.items():
            p.copy_(snapshot[n])
        reader.compare(x[valid[:64]], m[valid[:64]])
        count = sum(
            int(torch.count_nonzero(reader.net.layers[n].q.float() - reader.base[n]))
            for n in reader.change
        )
        metrics = {
            "epochs": curve,
            "retained": chosen,
            "changes": count,
            "fit": len(fit),
            "check": len(valid),
        }
        bank.save(tag, 8, reader.values(bank), recipe, metrics, regions=["readout"])
        print(tag, chosen, count, curve[0], curve[chosen], flush=True)
        reader.install({})


def main(keys, job, options, n, seed, epochs):
    prepare()
    bank = Bank(TAG)
    if (
        (bank.root / "locked.json").exists()
        or not job.isalpha()
        or set(options) - set(OPTIONS)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Invalid or frozen experiment")
    crops, record = fit_crops(n, seed, True)
    ref = teacher(bank, crops)
    reports = {}
    for i, key in enumerate(keys):
        if key.split("_")[-1] != "w8":
            raise ValueError("Use an unchanged W8 reader")
        net = load(bank, key)
        data = features(net, crops)
        results = {}
        for option in options:
            tag = job + str(i) + option
            train(bank, key, net, data, ref, record, tag, option, epochs)
            results[option] = "_".join([*key.split("_")[:-1], tag])
        reports[key] = {"cases": results}
        del net, data
    receipt(bank.root / f"local_{job}.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="vdms")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1221)
    p.add_argument("--epochs", type=int, default=8)
    a = p.parse_args()
    main(a.keys, a.job, a.options, a.n, a.seed, a.epochs)
