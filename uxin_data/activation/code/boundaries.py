"""Store intermediate feature boundaries at the same precision as matrix inputs.

Uses the frozen S16 graph and the M04 layer-boundary graph. Where a producer
already encoded the consumer's groups, pass its codes and steps directly.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from act_ops import restore, zone
from adaptive.narrow_m04 import Narrow
from integer_ops import matmul, rshift, signed_div
from m04_integer import RD, TP, P
from s16_integer import S16, enlarge, hadamard, max5, xnor


@dataclass
class Feature:
    codes: torch.Tensor
    step: torch.Tensor | None
    g: int
    bits: int

    @property
    def shape(self):
        return self.codes.shape

    @property
    def device(self):
        return self.codes.device

    def restore(self):
        if self.step is None:
            return self.codes
        return restore(self.codes, self.step, self.g)

    def map(self, f):
        return Feature(
            f(self.codes),
            None if self.step is None else f(self.step),
            self.g,
            self.bits,
        )

    def tokens(self, start, end):
        return self.map(lambda x: x[:, start:end].contiguous())

    def split(self):
        assert self.codes.shape[-1] % (self.g * 2) == 0
        return tuple(
            self.map(lambda x, i=i: x.chunk(2, -1)[i].contiguous()) for i in range(2)
        )


def merge(*parts):
    c = parts[0]
    assert all((u.g, u.bits) == (c.g, c.bits) for u in parts)
    return Feature(
        torch.cat([v.codes for v in parts], -1),
        None if c.step is None else torch.cat([v.step for v in parts], -1),
        c.g,
        c.bits,
    )


@triton.jit
def _consume(Q, T, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    q = tl.load(Q + i, i < N, 0)
    if tl.program_id(0) == 0:
        tl.atomic_add(T, N.to(tl.int64))
        tl.atomic_add(T + 1, tl.full((), 1, tl.int64))
    total = tl.sum((q != 0).to(tl.int32))
    tl.atomic_add(T + 2, total.to(tl.int64), total > 0)


def product(layer, x):
    if not isinstance(x, Feature):
        return layer(x)
    g = layer.op.g
    policy = layer.policy
    b = policy.bits[layer.region]
    if x.step is None or x.g != g or b != x.bits or x.step.dtype != torch.int16:
        return layer(x.restore())
    q = x.codes.contiguous()
    s = x.step.contiguous()
    # This row counts only inputs to products. The actual rounding statistics
    # belong to the producer, whose code is reused without a second rounding.
    spec = ("input", layer.region, layer.key + " [stored]", g, b, 16)
    tid = policy.sites.setdefault(spec, len(policy.sites))
    _consume[(triton.cdiv(q.numel(), 1024),)](q, policy.tensors[tid], q.numel(), 1024)
    return layer.op.codes(q, s)


class Storage:
    def save(self, region, key, x, *, wide=False):
        g = next(
            g for g in (16, 8, 4, 2, 1) if g <= self.width and x.shape[-1] % g == 0
        )
        b = self.aq.bits[region]
        if self.identity:
            return Feature(x, None, g, b)
        q, s = self.aq.compress(region, key, x, g, "feature", wide)
        return Feature(q, s, g, b)


class FullYOLO(Storage, S16):
    width = 8

    def __init__(self, net, aq, identity):
        self.__dict__.update(net.__dict__)
        self.aq = aq
        self.identity = identity

    def store(self, k, x):
        return self.save(zone("s16", k), k, x)

    def linear(self, name, x):
        self.used.add(name)
        return product(self.layers[name], x)

    def cv(self, name, x, act=True):
        y = self.linear(name + ".conv", x)
        return self.store(name, self.silu(y) if act else y)

    def down(self, name, x):
        inner = self.store(name + ".spatial", self.linear(name + ".conv.spatial", x))
        return self.store(
            name + ".expand", self.silu(self.linear(name + ".conv.expand", inner))
        )

    def bottleneck(self, name, x):
        y = self.cv(name + ".cv2", self.cv(name + ".cv1", x))
        return self.store(name + ".skip", x.restore() + y.restore())

    def c3(self, name, x):
        a, b = self.cv(name + ".cv1", x).split()
        mid = name + ".m.0"
        if name == "22":
            y = self.psa(mid + ".1", self.bottleneck(mid + ".0", b))
        else:
            y = self.cv(mid + ".cv1", b)
            for i in range(2):
                y = self.bottleneck(mid + ".m." + str(i), y)
            y = self.cv(mid + ".cv3", merge(y, self.cv(mid + ".cv2", b)))
        return self.cv(name + ".cv2", merge(a, b, y))

    def attention(self, name, x):
        batch, h, w, _ = x.shape
        assert max(h, w) <= 32
        count = h * w
        qkv = [self.cv(name + ".qkv." + k, x, False) for k in ("q", "k", "v")]
        q, k, v = [
            it.restore().reshape(batch, count, 4, -1).transpose(1, 2) for it in qkv
        ]
        prefix = name + ".score.affine.cached_"
        scale = self.tables[prefix + "scale_codes"]
        score = xnor(q, k) * scale[None, :, 0, None, None]
        score += xnor(hadamard(q), hadamard(k)) * scale[None, :, 1, None, None]
        z = torch.arange(count, device=x.device)
        for axis, coord in (("x", z % w), ("y", z // w)):
            delta = coord[:, None] - coord[None, :] + 31
            score += self.tables[prefix + "bias_" + axis][:, delta]
        u = rshift(score - score.amax(-1, keepdim=True), 2).clamp(-2560, 0) + 2560
        lut = self.tables[name + ".normalizer.exp.endpoint_table"]
        j = (u >> 7).clamp_max(19)
        lo = lut[j]
        weights = lo + (((lut[j + 1] - lo) * (u - (j << 7))) >> 7)
        mix = signed_div(matmul(weights, v), weights.sum(-1, keepdim=True)).int()
        mixed = self.store(name + ".mix", mix.transpose(1, 2).reshape(x.shape))
        pos = self.cv(name + ".pe", qkv[2], False)
        return self.cv(name + ".proj", mixed.restore() + pos.restore(), False)

    def psa(self, key, x):
        att = self.attention(key + ".attn", x)
        y = self.store(key + ".attention_skip", x.restore() + att.restore())
        z = self.cv(key + ".ffn.1", self.cv(key + ".ffn.0", y), False)
        return self.store(key + ".ffn_skip", y.restore() + z.restore())

    def trunk(self, pixels):
        assert pixels.dtype == torch.uint8 and pixels.ndim == 4 and pixels.shape[1] == 3
        assert pixels.is_cuda and not (pixels.shape[2] % 32 or pixels.shape[3] % 32)
        self.used.add("0.conv")
        raw = self.layers["0.conv"].codes(pixels.permute(0, 2, 3, 1).contiguous(), None)
        x = self.cv("1", self.store("0", self.silu(raw)))
        c3 = self.c3("4", self.cv("3", self.c3("2", x)))
        c4 = self.c3("6", self.down("5", c3))
        c5 = self.c3("8", self.down("7", c4))
        stack = [self.cv("9.cv1", c5, False)]
        for i in range(3):
            stack.append(self.store("9.max" + str(i), max5(stack[-1].restore())))
        x = self.store(
            "9.skip", self.cv("9.cv2", merge(*stack)).restore() + c5.restore()
        )
        left, right = self.cv("10.cv1", x).split()
        p5 = self.cv("10.cv2", merge(left, self.psa("10.m.0", right)))
        p4 = self.c3("13", merge(p5.map(enlarge), c4))
        p3 = self.c3("16", merge(p4.map(enlarge), c3))
        m4 = self.c3("19", merge(self.down("17", p3), p4))
        m5 = self.c3("22", merge(self.down("20", m4), p5))
        return p3, m4, m5


class FullPose(Storage, Narrow):
    width = 16

    def __init__(self, net, aq, identity):
        self.net = net
        self.counts = net.counts
        self.unused = net.unused
        self.aq = aq
        self.identity = identity

    def fc(self, region, k, x):
        self.net.called.add(k)
        out = product(self.net.layers[k], x)
        if k in (RD + "selector.2", RD + "direct.2", RD + "offset", RD + "confidence"):
            # Final logits feed competition and coordinate decoding at Q13.
            return Feature(out, None, 1, 0)
        return self.save(region, k, out, wide=k.endswith(".phase_mixer"))

    def directions(self, key, z):
        index, order, reverse, paths, *_ = self.net.scans[key]
        projected = []
        deltas = []
        for i, (proj, dt) in enumerate(paths):
            path = z.map(lambda x, i=i: x.flatten(1, 2)[:, order[i]].contiguous())
            y = product(proj, path)
            projected.append(self.save("ss2d", key + f".bc.{i}", y[..., -2:]))
            deltas.append(self.save("ss2d", key + f".step.{i}", dt(y[..., :-2])))
        _, _, _, _, skip, bias, curves = self.net.scans[key]
        bc = [it.restore() for it in projected]
        raw = self.net.run_scan(
            z.restore().flatten(1, 2)[:, order].contiguous(),
            torch.stack([v.restore() for v in deltas], 1),
            torch.stack([v[..., 0] for v in bc], 1),
            torch.stack([v[..., 1] for v in bc], 1),
            skip,
            bias,
            curves,
            self.net.sp,
            self.counts[index],
        )
        if index == 0:
            # No extra rounding between the permutation and phase_mixer.
            arrange = raw.flatten(1, 2)[:, order.flatten().argsort()].reshape(z.shape)
            return self.fc("ss2d", key + ".phase_mixer", arrange)
        v = self.save("ss2d", key + ".directions", raw, wide=True).restore()
        combined = (v[:, 0, reverse[0]] + v[:, 1, reverse[1]]).reshape(z.shape)
        return self.save("ss2d", key + ".scan", combined, wide=True)

    def transformer(self, features):
        region = "transformer"
        n = len(features.codes)
        visual = self.fc(
            region,
            TP + "patch_to_embedding",
            features.map(lambda x: x.reshape(n, 48, -1)),
        )
        x = self.tokens(visual, True)
        layers = TP + "transformer.layers."
        memory = reused = None
        for i in range(4):
            attn = layers + str(i) + ".0.fn."
            if i == 2:
                reused = self.fc(
                    region, attn + "fn.to_qkv", self.norm(region, attn + "norm", memory)
                )
            qkv = self.fc(
                region, attn + "fn.to_qkv", self.norm(region, attn + "norm", x)
            )
            att = self.attention(attn, qkv, reused)
            x = self.add(
                region,
                attn + "attn.skip",
                x,
                self.fc(region, attn + "fn.to_out.0", att),
            )
            z = self.norm(region, layers + str(i) + ".1.fn.norm", x)
            path = layers + str(min(i, 2)) + ".1.fn.fn.net."
            z = self.act(region, path + "1", self.fc(region, path + "0", z))
            x = self.add(region, attn + "mlp.skip", x, self.fc(region, path + "3", z))
            if i == 0:
                x = self.tokens(x, False)
            if i == 1:
                memory = x.tokens(17, 65)
                x = x.tokens(0, 17)
        for path in (
            "pose_interaction.core.within_norm_2",
            "pose_interaction.core.within_norm",
            "mlp_head.0",
        ):
            x = self.norm(region, TP + path, x)
        return x, memory

    def read(self, joints, memory):
        from m04_integer import interp

        zone = "readout"
        v = self.fc(zone, "model.project_cell", memory)
        local = self.fc(zone, "model.student.local", joints)
        local = self.save(zone, "local.relu", local.restore().clamp_min(0))
        q = self.add(
            zone,
            "query.skip",
            self.fc(zone, "model.project_query", joints),
            self.fc(zone, "model.student.delta", local),
        )
        vectors = []
        masses = []
        sites = []
        # Keep the original four-joint tiles and the 48-way selection rule.
        for first in range(0, 17, 4):
            block = q.tokens(first, first + 4)
            pairs = self.save(
                zone,
                "pairs",
                rshift(
                    block.restore().long()[:, :, None] * v.restore()[:, None], P
                ).int(),
            )
            logits = self.project("selector", pairs).restore().squeeze(-1)
            mass = (
                logits.clamp_min(0)
                + interp(logits, self.net.lut["mass_softplus"], 4096)
                + 2
            )
            selected = mass.argmax(-1, keepdim=True)

            def pick(a, selected=selected):
                return a.gather(
                    2, selected[..., None].expand(-1, -1, 1, a.shape[-1])
                ).squeeze(2)

            vectors.append(pairs.map(pick))
            masses.append(mass)
            sites.append(selected.squeeze(2))
        chosen = Feature(
            torch.cat([a.codes for a in vectors], 1),
            None if self.identity else torch.cat([a.step for a in vectors], 1),
            vectors[0].g,
            vectors[0].bits,
        )
        selected = torch.cat(sites, 1)
        mass = Feature(torch.cat(masses, 1), None, 1, 0)
        return self.finish(
            q,
            mass,
            selected,
            self.project("direct", chosen),
            self.fc(zone, RD + "offset", chosen),
        )


def features(net, policy, identity=False):
    return (FullYOLO if policy.tag == "s16" else FullPose)(net, policy, identity)
