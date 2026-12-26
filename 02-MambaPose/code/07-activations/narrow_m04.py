"""Run the M04 operator graph with explicitly encoded layer boundaries."""

import torch

from integer_ops import rshift, signed_div
from m04_integer import BB, RD, TP, P, U, interp, sqrt_floor

if __package__:
    from .narrow_codec import MODES, Block
else:
    from narrow_codec import MODES, Block

ZONES = ("backbone", "ss2d", "transformer", "readout")


class Narrow:
    def __init__(self, net, policy, observe=None):
        self.net = net
        self.counts = net.counts
        self.unused = net.unused
        self.policy = dict(zip(ZONES, policy.split("_"), strict=True))
        if not all(m in MODES for m in self.policy.values()) or net.trace is not None:
            raise ValueError(
                "Expected four fixed feature formats and no retained wide trace"
            )
        self.observe = observe

    def save(self, zone, key, x):
        b = Block(x, self.policy[zone])
        if self.observe is not None:
            self.observe(zone, key, x, b)
        return b

    def fc(self, zone, k, x):
        return self.save(zone, k, self.net.affine(k, x.restore()))

    def norm(self, zone, k, x):
        return self.save(zone, k, self.net.norm(k, x.restore()))

    def act(self, zone, k, x):
        return self.save(zone, k, self.net.act(k, x.restore()))

    def add(self, zone, k, x, y):
        return self.save(zone, k, x.restore() + y.restore())

    def scan(self, key, z, projected, deltas):
        index, order, _, _, skip, bias, curves = self.net.scans[key]
        u = z.restore().flatten(1, 2)[:, order].contiguous()
        parts = [x.restore() for x in projected]
        return self.save(
            "ss2d",
            key + ".directions",
            self.net.run_scan(
                u,
                torch.stack([x.restore() for x in deltas], 1),
                torch.stack([x[..., -2] for x in parts], 1),
                torch.stack([x[..., -1] for x in parts], 1),
                skip,
                bias,
                curves,
                self.net.sp,
                self.counts[index],
            ),
        )

    def directions(self, key, z):
        index, order, reverse, paths, *_ = self.net.scans[key]
        projected = []
        deltas = []
        for g, (proj, dt) in enumerate(paths):
            # Select the required path at the input of its first product.
            y = self.save(
                "ss2d",
                key + f".project.{g}",
                proj(z.restore().flatten(1, 2)[:, order[g]]),
            )
            projected.append(y)
            deltas.append(
                self.save("ss2d", key + f".step.{g}", dt(y.restore()[..., :-2]))
            )
        out = self.scan(key, z, projected, deltas)
        if index == 0:
            arranged = (
                out.restore()
                .flatten(1, 2)[:, order.flatten().argsort()]
                .reshape(z.codes.shape)
            )
            mixer = key + ".phase_mixer"
            return self.save("ss2d", mixer, self.net.affine(mixer, arranged))
        a = out.restore()
        return self.save(
            "ss2d",
            key + ".scan",
            (a[:, 0, reverse[0]] + a[:, 1, reverse[1]]).reshape(z.codes.shape),
        )

    def ss2d(self, key, x):
        zone = "ss2d"
        z = self.fc(zone, key + ".in_proj", x)
        z = self.act(zone, key + ".act", self.fc(zone, key + ".conv2d", z))
        unpacked = self.directions(key, z)
        return self.fc(
            zone, key + ".out_proj", self.norm(zone, key + ".out_norm", unpacked)
        )

    def stem(self, rgb):
        net = self.net
        x = signed_div(((rgb.permute(0, 2, 3, 1).int() << 8) - net.mean) * U, net.std)
        return self.save("backbone", "rgb", x)

    def backbone(self, rgb):
        zone = "backbone"
        x = self.stem(rgb)
        block = BB + "patch_embed."
        x = self.norm(zone, block + "2", self.fc(zone, block + "0", x))
        x = self.norm(
            zone,
            block + "7",
            self.fc(zone, block + "5", self.act(zone, block + "4", x)),
        )
        for i, depth in enumerate((1, 1, 2, 1)):
            stage = BB + f"layers.{i}."
            for j in range(depth):
                p = stage + f"blocks.{j}."
                z = self.norm(zone, p + "norm", x)
                y = self.ss2d(p + "op", z) if i else self.fc(zone, p + "op.deploy", z)
                x = self.add(zone, p + "residual", x, y)
                z = self.fc(zone, p + "mlp.fc1", self.norm(zone, p + "norm2", x))
                y = self.fc(zone, p + "mlp.fc2", self.act(zone, p + "mlp.act", z))
                x = self.add(zone, p + "mlp.skip", x, y)
                del y, z
            if i == 3:
                break
            p = stage + "downsample."
            if i < 2:
                x = self.fc(zone, p + "1", x)
            else:
                x = self.fc(zone, p + "1.1", self.fc(zone, p + "1.0", x))
            x = self.norm(zone, p + "3", x)
        return self.norm(zone, BB + "outnorm3", x)

    def tokens(self, visual, first):
        v = visual.restore()
        if first:
            features = torch.cat(
                (self.net.joint.expand(len(v), -1, -1), v + self.net.pos), 1
            )
        else:
            features = torch.cat((v[:, :17], v[:, 17:] + self.net.pos), 1)
        return self.save("transformer", "joint_and_visual" + str(int(first)), features)

    def attention(self, p, qkv, reused):
        q, k, v = qkv.restore().chunk(3, -1)
        if reused is not None:
            _, kv, vv = reused.restore().chunk(3, -1)
            k, v = torch.cat((k, kv), 1), torch.cat((v, vv), 1)
        return self.save("transformer", p + "attention", self.net.attend(q, k, v))

    def transformer(self, features):
        zone = "transformer"
        n = len(features.codes)
        name = TP + "patch_to_embedding"
        visual = self.save(
            zone, name, self.net.affine(name, features.restore().reshape(n, 48, 768))
        )
        x = self.tokens(visual, True)
        layers = TP + "transformer.layers."
        memory = reused = None
        for i in range(4):
            p = layers + str(i) + ".0.fn."
            if i == 2:
                reused = self.fc(
                    zone, p + "fn.to_qkv", self.norm(zone, p + "norm", memory)
                )
            qkv = self.fc(zone, p + "fn.to_qkv", self.norm(zone, p + "norm", x))
            att = self.attention(p, qkv, reused)
            x = self.add(
                zone, p + "attn.skip", x, self.fc(zone, p + "fn.to_out.0", att)
            )
            z = self.norm(zone, layers + str(i) + ".1.fn.norm", x)
            path = layers + str(min(i, 2)) + ".1.fn.fn.net."
            z = self.act(zone, path + "1", self.fc(zone, path + "0", z))
            x = self.add(zone, p + "mlp.skip", x, self.fc(zone, path + "3", z))
            if i == 0:
                x = self.tokens(x, False)
            if i == 1:
                # The split is on complete groups. No second rounding is needed.
                memory = x.tokens(17, 65)
                x = x.tokens(0, 17)
            del z, att, qkv
        for path in (
            "pose_interaction.core.within_norm_2",
            "pose_interaction.core.within_norm",
            "mlp_head.0",
        ):
            x = self.norm(zone, TP + path, x)
        return x, memory

    def project(self, key, x):
        zone = "readout"
        p = RD + key + "."
        z = self.act(zone, p + "1", self.fc(zone, p + "0", x))
        return self.fc(zone, p + "2", z)

    def decode(self, q, mass, selected, direct, off):
        # Fixed-point coordinate and confidence decoding.
        def tanh(key, z):
            return rshift(interp(z, self.net.lut[key + "_tanh"], 4096), 15 - P)

        a = direct.restore()
        mu = tanh("mu", a[..., :2])
        var = a[..., 2:4]
        variance = var.clamp_min(0) + interp(
            var, self.net.lut["variance_softplus"], 4096
        )
        rho = tanh("cross", a[..., 4:5])
        cross = rshift(
            rho * sqrt_floor(variance.long().prod(-1, keepdim=True).clamp_min(1)), P
        )
        delta = 4 * tanh("offset", off.restore())
        xy = self.net.corner[selected.long()] + 16 * (mu + U) + delta
        cap = torch.tensor([191 * U, 255 * U], device=xy.device, dtype=torch.int32)
        xy = rshift(torch.minimum(xy.clamp_min(0), cap), P - 7).short()
        m = mass.restore()
        pi = signed_div(
            m.gather(-1, selected.long()[..., None]).long() * U, m.sum(-1, keepdim=True)
        )
        query = torch.cat((q.restore(), variance, cross.int(), pi.int()), -1)
        return xy, self.save("readout", "confidence_input", query)

    def finish(self, q, mass, selected, direct, off):
        xy, query = self.decode(q, mass, selected, direct, off)
        conf = self.fc("readout", RD + "confidence", query)
        score = (
            interp(conf.restore().squeeze(-1), self.net.lut["score_sigmoid"], 4096)
            .clamp(0, 32767)
            .short()
        )
        return {"xy": xy, "selected": selected.char(), "score": score}

    def mass(self, logits):
        z = logits.restore().squeeze(-1)
        scores = z.clamp_min(0) + interp(z, self.net.lut["mass_softplus"], 4096) + 2
        return self.save("readout", "mass", scores)

    def read(self, joints, memory):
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
        pairs = self.save(
            zone,
            "pairs",
            rshift(q.restore().long()[:, :, None] * v.restore()[:, None], P).int(),
        )
        mass = self.mass(self.project("selector", pairs))
        selected = mass.restore().argmax(-1).char()
        chosen = self.save(
            zone,
            "selected_pairs",
            pairs.restore()
            .gather(2, selected.long()[..., None, None].expand(-1, -1, 1, 24))
            .squeeze(2),
        )
        return self.finish(
            q,
            mass,
            selected,
            self.project("direct", chosen),
            self.fc(zone, RD + "offset", chosen),
        )

    def __call__(self, rgb):
        if (
            rgb.dtype != torch.uint8
            or not rgb.is_cuda
            or tuple(rgb.shape[1:]) != (3, 256, 192)
        ):
            raise ValueError("Expected RGB CUDA uint8 [N,3,256,192]")
        result = self.read(*self.transformer(self.backbone(rgb)))
        if self.net.called != set(self.net.layers):
            raise ValueError("Not all projection layers ran")
        return result
