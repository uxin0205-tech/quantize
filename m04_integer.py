"""Standalone integer CUDA implementation of the M04 pose path including E-1 scan."""

import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from e1_decode import decode
from integer_ops import Origin, Product, matmul, rshift, signed_div

P = 13
U = 1 << P
BB = "model.model.base.backbone."
TP = "model.model.base.head.tokenpose."
RD = "model.model.reader."


def magnitude(x):
    # floor(log2(x)), with -1 at zero. All operations are integer shifts.
    shift = -(x == 0).int()
    z = x
    for bits in (32, 16, 8, 4, 2, 1):
        off = (z >= (1 << bits)).int() * bits
        shift = shift + off
        z = z >> off
    return shift


def sqrt_floor(x):
    # Newton iteration from the power-of-two upper bound.
    t = 1 << ((magnitude(x.clamp_min(1)) >> 1) + 1).long()
    for _ in range(6):
        t = torch.minimum(t, (t + x // t) >> 1)
    return t


@triton.jit
def _scan_inputs(
    U0,
    DX,
    B,
    BIAS,
    ROM,
    SP,
    ALPHA,
    INCR,
    N,
    G: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    TILE: tl.constexpr,
):
    j = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ch = (j // (C * L) % G) * C + j % C
    valid = j < N
    u = tl.load(U0 + j, valid, 0).to(tl.int64)
    delta = tl.load(DX + j, valid, 0).to(tl.int32)
    s = delta + tl.load(BIAS + ch).to(tl.int32)
    # Softplus at Q13 using the release's 33 Q15 residual nodes.
    t = tl.minimum(tl.abs(s), 65536)
    i = tl.minimum(t >> 11, 31)
    lo = tl.load(SP + i).to(tl.int32)
    hi = tl.load(SP + i + 1).to(tl.int32)
    residual = (lo * 2048 + (t - i * 2048) * (hi - lo) + 4096) >> 13
    dt = tl.maximum(s, 0) + residual
    # Q15 transition coefficient. Store alpha-16384 in signed INT16.
    width = 196608 // R
    z = tl.minimum(tl.maximum(s + 98304, 0), 196608)
    col = tl.minimum(z // width, R - 1)
    idx = ch * R + col
    right = tl.load(ROM + idx).to(tl.int32)
    if G == 4:
        left = tl.load(ROM + tl.maximum(ch * R, idx - 1)).to(tl.int32)
    else:
        left = tl.load(ROM + idx - 1, col > 0, 16384).to(tl.int32)
    v = (
        (left + 16384) * width + (z - col * width) * (right - left) + width // 2
    ) // width
    b = tl.load(B + j // C, valid, 0).to(tl.int64)
    # Round the first product to Q20 before multiplying by u.
    inc = ((((dt.to(tl.int64) * b + 32) >> 6) * u) + 4096) >> 13
    tl.store(ALPHA + j, v - 16384, valid)
    tl.store(INCR + j, inc, valid)


@triton.jit
def _state(
    U0,
    INCR,
    ALPHA,
    SHIFT,
    C0,
    SKIP,
    OUT,
    CLIPS,
    G: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    base = group * C * L + j
    ch = group % G * C + j
    active = j < C
    exp = tl.load(SHIFT + group * C + j, active, 0).to(tl.int32)
    skip = tl.load(SKIP + ch, active, 0).to(tl.int64)
    h = tl.full((BLOCK,), 0, tl.int16)
    clips = tl.full((BLOCK,), 0, tl.int32)
    for t in range(L):
        i = base + t * C
        u = tl.load(U0 + i, active, 0).to(tl.int64)
        delta = tl.load(INCR + i, active, 0).to(tl.int64)
        coeff = tl.load(ALPHA + i, active, 0).to(tl.int32) + 16384
        c = tl.load(C0 + group * L + t).to(tl.int64)
        update = ((delta >> tl.maximum(exp - 1, 0)) + (exp > 0).to(tl.int64)) >> (
            exp > 0
        ).to(tl.int32)
        candidate = ((coeff * h.to(tl.int32) + 16384) >> 15) + update.to(tl.int32)
        clips += ((candidate < -32768) | (candidate > 32767)).to(tl.int32)
        h = tl.minimum(tl.maximum(candidate, -32768), 32767).to(tl.int16)
        # Q20 state, Q13 output, Q13 skip path.
        val = (((h.to(tl.int64) << exp) * c + 524288) >> 20) + ((u * skip + 4096) >> 13)
        tl.store(OUT + i, tl.minimum(2147483647, tl.maximum(-2147483647, val)), active)
        clips += ((val > 2147483647) | (val < -2147483647)).to(tl.int32)
    tl.store(CLIPS + group * C + j, clips, active)


def scan(u, delta, b, c, skip, bias, curves, softplus, diagnostics, schedule=None):
    batch, groups, length, channels = u.shape
    points = curves.shape[-1]
    assert tuple(curves.shape) == (groups * channels, points)
    assert points in (16, 32) and length in (48, 192)
    alpha = torch.empty_like(u, dtype=torch.int16)
    inc = torch.empty_like(u, dtype=torch.int64)
    _scan_inputs[(triton.cdiv(u.numel(), 512),)](
        u,
        delta.contiguous(),
        b.contiguous(),
        bias,
        curves,
        softplus,
        alpha,
        inc,
        u.numel(),
        groups,
        channels,
        length,
        points,
        512,
    )
    # A state with 0 <= alpha <= 1 is a convex combination of contiguous
    # suffix sums. Their range is at most max(prefix)-min(prefix), including 0.
    prefix = inc.cumsum(2)
    bound = prefix.amax(2).clamp_min(0) - prefix.amin(2).clamp_max(0)
    shift = (magnitude(bound // 32000) + 1).char()
    if schedule is not None:  # optional calibration or controlled ablation
        shift = schedule(shift).contiguous()
    out = torch.empty_like(u)
    counts = torch.empty_like(shift, dtype=torch.int32)
    _state[(batch * groups, triton.cdiv(channels, 128))](
        u,
        inc,
        alpha,
        shift,
        c.contiguous(),
        skip,
        out,
        counts,
        groups,
        channels,
        length,
        128,
    )
    diagnostics[0] += counts.sum()
    diagnostics[1] += u.numel()
    return out


def interp(x, table, center):
    # Grid spacing 1/256 and fixed Q13 input. Exact signed linear interpolation.
    t = (x + center * 32).clamp(0, 32 * (table.numel() - 1))
    j = (t >> 5).clamp_max(table.numel() - 2)
    lo = table[j].int()
    return lo + rshift((table[j + 1].int() - lo) * (t - (j << 5)), 5)


class M04:
    run_scan = staticmethod(scan)

    def __init__(self, path, table_path=None):
        path = Path(path)
        src = self.src = Origin(path, "m04")
        folder = (
            (path if (path / "tables.npz").exists() else path.parent / "tables")
            if table_path is None
            else Path(table_path)
        )
        with np.load(folder / "tables.npz", allow_pickle=False) as data:
            if any(data[k].dtype != np.int16 for k in data.files):
                raise TypeError("Unexpected noninteger LUT")
            lut = {k: torch.from_numpy(data[k]).cuda() for k in data.files}
        self.lut = {
            k: lut[v]
            for k, v in json.loads((folder / "sites.json").read_text()).items()
        }
        self.layers, self.norms, self.scans = {}, {}, {}
        self.counts = torch.zeros((4, 2), device="cuda", dtype=torch.int64)
        self.trace = None
        self.mean = src.constant("model.model.base.data_preprocessor.mean", 8).flatten()
        self.std = src.constant("model.model.base.data_preprocessor.std", 8).flatten()
        self.joint = src.constant(TP + "keypoint_token", P)
        self.pos = src.constant(TP + "pos_embedding", P)
        self.corner = src.constant(RD + "origin", P)
        self.sp = src.constant("model._softplus_nodes", 15).short()
        curves = list(decode(torch.from_numpy(src.rom.copy()).cuda()))
        for name, (_, shape) in src.raw.items():
            if not name.endswith(".weight"):
                continue
            key = name[:-7]
            if len(shape) == 1:
                self.norms[key] = (src.take(name, 20), src.take(key + ".bias", P))
                continue
            d = shape[1] == 1 and len(shape) == 4
            c = shape[0] if d else shape[1]
            width = next(g for g in (16, 8, 4, 2, 1) if c % g == 0)
            down = ".patch_embed." in key or key.endswith(
                (".downsample.1", ".downsample.1.0")
            )
            self.layers[key] = Product(
                src, key, width, stride=2 if down else 1, depth=d, in_frac=P, out_frac=P
            )
        for i, level in enumerate(
            ("1.blocks.0", "2.blocks.0", "2.blocks.1", "3.blocks.0")
        ):
            key = BB + "layers." + level + ".op"
            order = self.lut["order" + str(i)].long()
            paths = []
            for g in range(len(order)):

                def project(suffix, width, key=key, g=g):
                    return Product(
                        src,
                        key,
                        width,
                        wname=key + suffix,
                        bias_name="-",
                        direction=g,
                        in_frac=P,
                        out_frac=P,
                    )

                paths.append(
                    (project(".x_proj_weight", 16), project(".dt_projs_weight", 4))
                )
            self.scans[key] = (
                i,
                order,
                order.argsort(-1),
                paths,
                src.constant(key + ".Ds", P),
                src.constant(key + ".dt_projs_bias", P),
                curves[i],
            )
        self.unused = sorted(set(src.raw) - src.used)
        if any(
            not n.endswith((".A_logs", "._gelu_residual_nodes")) for n in self.unused
        ):
            raise ValueError(self.unused)
        self.called = set()

    def mark(self, key, z):
        if self.trace is not None:
            self.trace[key] = z.detach()
        return z

    def affine(self, key, x):
        self.called.add(key)
        z = self.layers[key](x)
        return self.mark(key, z)

    def norm(self, key, x):
        weight, bias = self.norms[key]
        # Normalize along the last axis. Pre-shift only exceptional SS2D rows
        # to keep the sum of squared centered values well inside INT64.
        v = x.long()
        if key.endswith(".out_norm"):
            extra = (magnitude(v.abs().amax(-1, keepdim=True)) - 23).clamp_min(0)
            v = v >> extra
        c = v.shape[-1]
        centered = (v << 2) - signed_div(v.sum(-1, keepdim=True) << 2, c)
        var = signed_div(centered.square().sum(-1, keepdim=True), c)
        # eps=1e-5, expressed in Q30. Newton iterations stay in integers.
        sd = sqrt_floor(var + 10737)
        z = signed_div(centered * weight, sd)
        return self.mark(key, (rshift(z, 20 - P) + bias).int())

    def act(self, name, x):
        return x.clamp_min(0) + interp(x, self.lut[name], 2048)

    def ss2d(self, key, x):
        index, order, reverse, paths, skip, bias, curves = self.scans[key]
        z = self.act(
            key + ".act", self.affine(key + ".conv2d", self.affine(key + ".in_proj", x))
        )
        b, h, w, inner = z.shape
        branches = z.flatten(1, 2)[:, order].contiguous()
        deltas, bs, cs = [], [], []
        for g, (proj, dt) in enumerate(paths):
            projected = proj(branches[:, g])
            deltas.append(dt(projected[..., :-2]))
            bs.append(projected[..., -2])
            cs.append(projected[..., -1])
        join = lambda v: torch.stack(v, dim=1)
        values = self.run_scan(
            branches,
            join(deltas),
            join(bs),
            join(cs),
            skip,
            bias,
            curves,
            self.sp,
            self.counts[index],
        )
        if index == 0:
            unpacked = values.flatten(1, 2)[:, order.flatten().argsort()].reshape(
                b, h, w, inner
            )
            unpacked = self.affine(key + ".phase_mixer", unpacked)
        else:
            unpacked = (values[:, 0, reverse[0]] + values[:, 1, reverse[1]]).reshape(
                b, h, w, inner
            )
        self.mark(key + ".scan", unpacked)
        return self.affine(key + ".out_proj", self.norm(key + ".out_norm", unpacked))

    def backbone(self, rgb):
        x = signed_div(((rgb.permute(0, 2, 3, 1).int() << 8) - self.mean) * U, self.std)
        block = BB + "patch_embed."
        x = self.norm(block + "2", self.affine(block + "0", x))
        x = self.norm(block + "7", self.affine(block + "5", self.act(block + "4", x)))
        for i, depth in enumerate((1, 1, 2, 1)):
            stage = BB + f"layers.{i}."
            for j in range(depth):
                p = stage + f"blocks.{j}."
                z = self.norm(p + "norm", x)
                y = self.ss2d(p + "op", z) if i else self.affine(p + "op.deploy", z)
                x = x + y
                z = self.affine(p + "mlp.fc1", self.norm(p + "norm2", x))
                x = x + self.affine(p + "mlp.fc2", self.act(p + "mlp.act", z))
            if i == 3:
                break
            p = stage + "downsample."
            if i < 2:
                x = self.affine(p + "1", x)
            else:
                x = self.affine(p + "1.1", self.affine(p + "1.0", x))
            x = self.norm(p + "3", x)
        return self.norm(BB + "outnorm3", x)

    def attend(self, q, k, v):
        def split(x):
            return x.reshape(len(x), -1, 8, 32).transpose(1, 2)

        logits = matmul(split(q), split(k).transpose(-2, -1))
        # Constant 5793/32768 approximates the inverse square root of head width 32.
        centered = logits - logits.amax(-1, keepdim=True)
        scores = rshift(centered * 5793, 15 + P).clamp(-16 * U, 0).int()
        weights = interp(scores, self.lut["exp"], 4096)
        values = signed_div(matmul(weights, split(v)), weights.sum(-1, keepdim=True))
        return values.int().transpose(1, 2).reshape_as(q)

    def transformer(self, features):
        n = len(features)
        visual = self.affine(TP + "patch_to_embedding", features.reshape(n, 48, 768))
        x = torch.cat((self.joint.expand(n, -1, -1), visual + self.pos), 1)
        layers = TP + "transformer.layers."
        memory = kv = vv = None
        for i in range(4):
            p = layers + str(i) + ".0.fn."
            if i == 2:
                x = x[:, :17]
                # The pair of joint-only blocks reuses visual K,V from block 2.
                mem = self.affine(p + "fn.to_qkv", self.norm(p + "norm", memory))
                _, kv, vv = mem.chunk(3, -1)
            q, k, v = self.affine(p + "fn.to_qkv", self.norm(p + "norm", x)).chunk(
                3, -1
            )
            if i >= 2:
                k, v = torch.cat((k, kv), 1), torch.cat((v, vv), 1)
            x = x + self.affine(p + "fn.to_out.0", self.attend(q, k, v))
            z = self.norm(layers + str(i) + ".1.fn.norm", x)
            # The last two layers share FFN weights but have distinct pre-norms.
            path = layers + str(min(i, 2)) + ".1.fn.fn.net."
            z = self.act(path + "1", self.affine(path + "0", z))
            x = x + self.affine(path + "3", z)
            if i == 0:
                x = torch.cat((x[:, :17], x[:, 17:] + self.pos), 1)
            if i == 1:
                memory = x[:, 17:]
        for path in (
            "pose_interaction.core.within_norm_2",
            "pose_interaction.core.within_norm",
            "mlp_head.0",
        ):
            x = self.norm(TP + path, x)
        return x, memory

    def read(self, joints, memory):
        v = self.affine("model.project_cell", memory)
        local = self.affine("model.student.local", joints).clamp_min(0)
        q = self.affine("model.project_query", joints) + self.affine(
            "model.student.delta", local
        )
        pairs = rshift(q.long()[:, :, None] * v[:, None], P).int()

        def project(key, x):
            key = RD + key + "."
            return self.affine(
                key + "2", self.act(key + "1", self.affine(key + "0", x))
            )

        def softplus(key, z):
            return z.clamp_min(0) + interp(z, self.lut[key + "_softplus"], 4096)

        def tanh(key, z):
            return rshift(interp(z, self.lut[key + "_tanh"], 4096), 15 - P)

        mass = softplus("mass", project("selector", pairs).squeeze(-1)) + 2
        selected = mass.argmax(-1)
        chosen = pairs.gather(
            2, selected[..., None, None].expand(-1, -1, 1, 24)
        ).squeeze(2)
        a = project("direct", chosen)
        mu = tanh("mu", a[..., :2])
        variance = softplus("variance", a[..., 2:4])
        rho = tanh("cross", a[..., 4:5])
        cross = rshift(
            rho * sqrt_floor(variance.long().prod(-1, keepdim=True).clamp_min(1)), P
        )
        delta = 4 * tanh("offset", self.affine(RD + "offset", chosen))
        xy = self.corner[selected] + 16 * (mu + U) + delta
        cap = torch.tensor([191 * U, 255 * U], device=xy.device, dtype=torch.int32)
        # Q7 pixel coordinates cover [0, 255] on signed INT16.
        xy = rshift(torch.minimum(xy.clamp_min(0), cap), P - 7).short()
        pi = signed_div(
            mass.gather(-1, selected[..., None]).long() * U, mass.sum(-1, keepdim=True)
        )
        query = torch.cat((q, variance, cross.int(), pi.int()), -1)
        raw = self.affine(RD + "confidence", query).squeeze(-1)
        score = interp(raw, self.lut["score_sigmoid"], 4096).clamp(0, 32767).short()
        return {"xy": xy, "selected": selected.char(), "score": score}

    def __call__(self, rgb):
        if (
            rgb.dtype != torch.uint8
            or not rgb.is_cuda
            or tuple(rgb.shape[1:]) != (3, 256, 192)
        ):
            raise ValueError("Expected a CUDA RGB byte tensor [N,3,256,192]")
        out = self.read(*self.transformer(self.backbone(rgb)))
        if self.called != set(self.layers):
            raise ValueError(
                "Missing layers " + str(sorted(set(self.layers) - self.called))
            )
        return out
