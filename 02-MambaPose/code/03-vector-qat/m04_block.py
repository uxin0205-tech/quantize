"""Refit only stored M04 group multipliers by propagating reader errors through attention."""

import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from integer_ops import recode
from m04_integer import TP, U
from region_fit import int_scale

from .grids import decode
from .m04_data import TAG, fit_crops, prepare, receipt
from .m04_local import Reader, indices, loss, ste, teacher
from .m04_readout import CELL, LOCAL, QUERY, load
from .m04_trace import effective
from .storage import Bank

# match vectors / add grid distribution / emphasize close pairs / QKV-only
OPTIONS = {
    "v": (0.0, False, False),
    "d": (1.0, False, False),
    "m": (1.0, True, False),
    "q": (1.0, True, True),
}
TEMP = "model.student.local"
LR = 0.006
LIMIT = 0.25


@dataclass
class Pair:
    raw: torch.Tensor
    grad: torch.Tensor

    def __add__(self, other):
        return Pair(self.raw + other.raw, self.grad + other.grad)

    def cut(self, s):
        return Pair(self.raw[:, s], self.grad[:, s])

    def split(self):
        return [
            Pair(a, b)
            for a, b in zip(self.raw.chunk(3, -1), self.grad.chunk(3, -1), strict=True)
        ]


def join(a, b):
    return Pair(torch.cat((a.raw, b.raw), 1), torch.cat((a.grad, b.grad), 1))


def const(raw):
    return Pair(raw, raw.float() / U)


class Output(Reader):
    """Frozen W8 readout, with a gradient to joint and visual token inputs."""

    def __init__(self, net, bank):
        super().__init__(net, bank, False)
        self.change.clear()
        layer = net.layers[TEMP]
        key = bank.names[TEMP + ".weight"]
        q, s, _ = decode(bank.data("w8")[key], layer.q)
        if not torch.equal(q, layer.q):
            raise ValueError("Unexpected reader")
        self.step[TEMP] = s

    def trace(self, z, mem):
        hidden, smooth = self.affine(TEMP, z.raw, z.grad)
        q1, p1 = self.affine(QUERY, z.raw, z.grad)
        q2, p2 = self.affine(LOCAL, hidden.clamp_min(0), smooth.clamp_min(0))
        cells, v = self.affine(CELL, mem.raw, mem.grad)
        return self.select(q1, p1, q2, p2, cells, v)


class Adjust:
    def __init__(self, net, bank, key, qkv_only):
        self.net = net
        self.read = Output(net, bank)
        self.groups = {}
        self.off = {}
        self.initial = {
            k: v
            for k, v in bank.components(key).items()
            if bank.owners.get(k) == "transformer"
        }
        for k, z in bank.matrices.items():
            if z != "transformer":
                continue
            name = bank.entries[k]["name"].removesuffix(".weight")
            layer = net.layers[name]
            q, s, shift = decode(self.initial[k], layer.q)
            if not torch.equal(q, layer.q) or not torch.equal(
                int_scale(s, shift)[0].flatten(), layer.mul
            ):
                raise ValueError(("Base multiplier", name))
            self.groups[name] = (k, q.float(), s, shift)
            if not qkv_only or name.endswith(".to_qkv"):
                self.off[name] = torch.nn.Parameter(torch.zeros_like(s))
        if len(self.off) != (4 if qkv_only else 15):
            raise ValueError("Unrecognized Transformer layout")
        self.weights = {}

    def install(self):
        self.weights = {}
        for name, (k, q, s, shift) in self.groups.items():
            layer = self.net.layers[name]
            scale = s
            if name in self.off:
                variable = s * (1 + self.off[name])
                mult, scale = int_scale(variable.detach(), shift)
                layer.mul.copy_(mult.flatten())
                scale = scale + (variable - variable.detach())
            if torch.is_grad_enabled():
                self.weights[name] = (q * scale).reshape(layer.n, layer.c)

    def values(self):
        result = self.initial.copy()
        changes = total = 0
        for name, (k, _, _, _) in self.groups.items():
            if name not in self.off:
                continue
            mult = self.net.layers[name].mul.cpu().numpy().copy()
            old = result[k]["mult"]
            if mult.shape != old.shape:
                raise ValueError("Changed multiplier count")
            changes += int((old != mult).sum())
            total += mult.size
            result[k] = dict(result[k], mult=mult)
        return result, changes, total

    def affine(self, name, x):
        layer = self.net.layers[name]
        a, s = recode(x.raw, layer.g)
        raw = layer.codes(a, s)
        if not torch.is_grad_enabled():
            return const(raw)
        value = ste(effective(a, s, layer.g), x.grad)
        smooth = F.linear(value, self.weights[name])
        return Pair(raw, ste(raw, smooth))

    def norm(self, name, x):
        raw = self.net.norm(name, x.raw)
        if not torch.is_grad_enabled():
            return const(raw)
        weight = self.net.norms[name][0].float() / (1 << 20)
        z = F.layer_norm(x.grad, (x.grad.shape[-1],), weight=weight, eps=1e-5)
        return Pair(raw, ste(raw, z))

    def attention(self, q, k, v):
        hard = self.net.attend(q.raw, k.raw, v.raw)
        if not torch.is_grad_enabled():
            return const(hard)

        def heads(x):
            return x.grad.view(len(hard), -1, 8, 32).transpose(1, 2)

        probs = F.softmax(heads(q) @ heads(k).transpose(-1, -2) / math.sqrt(32), -1)
        smooth = (probs @ heads(v)).transpose(1, 2).reshape_as(hard)
        return Pair(hard, ste(hard, smooth))

    def forward(self, x):
        self.install()
        if isinstance(x, Pair):
            n = len(x.raw)
            projected = Pair(x.raw.reshape(n, 48, 768), x.grad.reshape(n, 48, 768))
        else:
            n = len(x)
            projected = const(x.reshape(n, 48, 768))
        visual = self.affine(TP + "patch_to_embedding", projected)
        pos = const(self.net.pos)
        tokens = join(const(self.net.joint.expand(n, -1, -1)), visual + pos)
        layers = TP + "transformer.layers."
        memory = km = vm = None
        for i in range(4):
            name = layers + str(i) + ".0.fn."
            if i == 2:
                tokens = tokens.cut(slice(0, 17))
                projected = self.affine(
                    name + "fn.to_qkv", self.norm(name + "norm", memory)
                )
                _, km, vm = projected.split()
            q, k, v = self.affine(
                name + "fn.to_qkv", self.norm(name + "norm", tokens)
            ).split()
            if i >= 2:
                k, v = join(k, km), join(v, vm)
            tokens = tokens + self.affine(name + "fn.to_out.0", self.attention(q, k, v))
            z = self.norm(layers + str(i) + ".1.fn.norm", tokens)
            prefix = layers + str(min(i, 2)) + ".1.fn.fn.net."
            z = self.affine(prefix + "0", z)
            z = Pair(*self.read.activate(z.raw, z.grad, prefix + "1", 2048))
            tokens = tokens + self.affine(prefix + "3", z)
            if i == 0:
                tokens = join(
                    tokens.cut(slice(0, 17)), tokens.cut(slice(17, None)) + pos
                )
            if i == 1:
                memory = tokens.cut(slice(17, None))
        for name in (
            "pose_interaction.core.within_norm_2",
            "pose_interaction.core.within_norm",
            "mlp_head.0",
        ):
            tokens = self.norm(TP + name, tokens)
        return tokens, memory

    def score(self, inputs, check=False):
        tokens, mem = self.forward(inputs)
        out = self.read.trace(tokens, mem)
        if check:
            with torch.no_grad():
                a, b = self.net.transformer(inputs)
                if not torch.equal(a, tokens.raw) or not torch.equal(b, mem.raw):
                    raise ValueError("Proxy changed Transformer activations")
                real = self.read.compare(a, b)
                if not all(
                    torch.equal(a, b) for a, b in zip(real[:3], out, strict=True)
                ):
                    raise ValueError("Proxy changed the readout")
        return out


def train(bank, key, crops, features, ref, record, tag, option, epochs):
    distill, weight, qkv = OPTIONS[option]
    parent = key.split("_")[2]
    bits = bank.info(parent)["bits"]
    recipe = {
        "student": key,
        "parent": parent,
        "input": record["input_sha256"],
        "source": bank.info(parent)["sha256"],
        "teacher": bank.hashes["w8"],
        "epochs": epochs,
        "lr": LR,
        "bound": LIMIT,
        "seed": record["seed"],
        "objective": list(OPTIONS[option]),
    }
    if (bank.store / tag).exists():
        if bank.info(tag)["recipe"] != recipe:
            raise ValueError("Changed training recipe")
        return
    fit, valid = indices(record)
    rng = torch.Generator(device="cuda").manual_seed(record["seed"])
    model = Adjust(load(bank, key), bank, key, qkv)
    optimizer = torch.optim.Adam(
        list(model.off.values()), lr=LR, eps=1e-10, foreach=False
    )
    curve = []
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            order = fit[torch.randperm(len(fit), generator=rng, device="cuda")]
            optimizer.param_groups[0]["lr"] = LR * (1 - 0.9 * (epoch - 1) / epochs)
            for j, idx in enumerate(order.split(64)):
                optimizer.zero_grad(set_to_none=True)
                out = model.score(
                    features[idx], check=(j == 0 and epoch in (1, epochs))
                )
                objective, _ = loss(out, ref, idx, distill, weight)
                objective.backward()
                if j == 0 and any(p.grad is None for p in model.off.values()):
                    raise ValueError("Missing sensitivity")
                optimizer.step()
                with torch.no_grad():
                    for p in model.off.values():
                        p.clamp_(-LIMIT, LIMIT)
        with torch.no_grad():
            metrics = []
            for j, idx in enumerate(valid.split(64)):
                out = model.score(features[idx], check=j == 0)
                metrics.append(
                    torch.stack(loss(out, ref, idx, distill, weight)) * len(idx)
                )
            value, rate = (torch.stack(metrics).sum(0) / len(valid)).tolist()
            if not (0 <= value < 1e5 and 0 <= rate <= 1):
                raise ArithmeticError("Nonfinite objective")
            curve.append(
                {"epoch": epoch, "objective": value, "changed_cells_fraction": rate}
            )
            if value < best:
                best = value
                snapshot = {k: v.detach().clone() for k, v in model.off.items()}
                chosen = epoch
    with torch.no_grad():
        for k, v in model.off.items():
            v.copy_(snapshot[k])
        model.score(features[:32], check=True)
        reference = model.net(crops[0].cuda())
        result, n, total = model.values()
        detail = {
            "fit": len(fit),
            "check": len(valid),
            "retained": chosen,
            "changes": n,
            "eligible": total,
            "epochs": curve,
        }
        bank.save(tag, bits, result, recipe, detail, regions=["transformer"])
        actual = load(bank, deployed(key, tag))(crops[0].cuda())
        if any(not torch.equal(v, actual[k]) for k, v in reference.items()):
            raise ValueError("Reloaded integer graph changed")
        print(tag, chosen, n, total, curve[0], curve[chosen], flush=True)


def deployed(key, tag):
    m = key.split("_")
    m[2] = tag
    return "_".join(m)


def main(keys, job, options, n, seed, epochs):
    prepare()
    bank = Bank(TAG)
    if (
        (bank.root / "locked.json").exists()
        or not job.isalpha()
        or set(options) - set(OPTIONS)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Frozen or invalid input")
    crops, record = fit_crops(n, seed, True)
    ref = teacher(bank, crops)
    all_cases = {}
    for i, key in enumerate(keys):
        if key.split("_")[-1] != "w8":
            raise ValueError("Need unmodified W8 reader")
        src = load(bank, key)
        with torch.no_grad():
            features = torch.cat([src.backbone(x.cuda()) for x in crops])
            if int(src.counts[:, 0].sum()):
                raise ValueError("SS2D saturation")
        del src
        cases = {}
        for opt in options:
            tag = job + str(i) + opt
            train(bank, key, crops, features, ref, record, tag, opt, epochs)
            cases[opt] = deployed(key, tag)
        all_cases[key] = {"cases": cases}
    receipt(bank.root / f"block_{job}.json", all_cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="vdmq")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1221)
    p.add_argument("--epochs", type=int, default=8)
    a = p.parse_args()
    main(a.keys, a.job, a.options, a.n, a.seed, a.epochs)
