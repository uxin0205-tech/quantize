"""Calibration-only reverse sensitivity for the M04 integer E-1 scan."""

import torch
import triton
import triton.language as tl

from m04_integer import U, _scan_inputs


@triton.jit
def _states(ALPHA, INC, E, H, C: tl.constexpr, L: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = j < C
    exp = tl.load(E + group * C + j, mask, 0).to(tl.int32)
    state = tl.full((BLOCK,), 0, tl.int16)
    for t in range(L):
        k = (group * L + t) * C + j
        alpha = tl.load(ALPHA + k, mask, 0).to(tl.int32) + 16384
        z = tl.load(INC + k, mask, 0)
        inc = ((z >> tl.maximum(exp - 1, 0)) + (exp > 0).to(tl.int64)) >> (exp > 0).to(
            tl.int32
        )
        value = ((alpha * state.to(tl.int32) + 16384) >> 15) + inc.to(tl.int32)
        state = tl.maximum(-32768, tl.minimum(32767, value)).to(tl.int16)
        tl.store(H + k, state, mask)


@triton.jit
def _reverse(
    ALPHA, G, READ, OUT, C: tl.constexpr, L: tl.constexpr, BLOCK: tl.constexpr
):
    group = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    active = j < C
    future = tl.full((BLOCK,), 0.0, tl.float32)
    for u in range(L):
        t = L - 1 - u
        k = (group * L + t) * C + j
        weight = tl.load(ALPHA + k, active, 0).to(tl.float32) + 16384.0
        c = tl.load(READ + group * L + t).to(tl.float32) / 8192.0
        here = tl.fma(tl.load(G + k, active, 0.0), c, future)
        tl.store(OUT + k, here, active)
        future = here * (weight / 32768.0)


def inputs(x, delta, b, bias, curves, sp):
    _, g, l, d = x.shape
    alpha = torch.empty_like(x, dtype=torch.int16)
    inc = torch.empty_like(x, dtype=torch.int64)
    _scan_inputs[(triton.cdiv(x.numel(), 512),)](
        x,
        delta.contiguous(),
        b.contiguous(),
        bias,
        curves,
        sp,
        alpha,
        inc,
        x.numel(),
        g,
        d,
        l,
        curves.shape[-1],
        512,
    )
    return alpha, inc


def reverse(a, grad, c):
    n, g, l, d = a.shape
    result = torch.empty_like(a, dtype=torch.float)
    _reverse[(n * g, triton.cdiv(d, 128))](
        a, grad.contiguous(), c.contiguous(), result, d, l, 128
    )
    return result


def history(x, delta, b, c, skip, bias, curves, sp, shift, y, verify):
    n, g, l, d = x.shape
    a, inc = inputs(x, delta, b, bias, curves, sp)
    h = torch.empty_like(a)
    _states[(n * g, triton.cdiv(d, 128))](a, inc, shift, h, d, l, 128)
    fixed = h.long() << shift[:, :, None, :].long()
    if verify is not False:
        reconstructed = (
            ((fixed * c[..., None] + 524288) >> 20)
            + ((x.long() * skip.view(1, g, 1, d) + 4096) >> 13)
        ).clamp(-2147483647, 2147483647)
        if not torch.equal(y, reconstructed):
            raise ValueError("State reconstruction differs from the deployment scan")
        # Check positive and negative adjoints with the upstream integer gates.
        grad = (((x.int() % 31) - 15).float() / 8).contiguous()
        trial = reverse(a, grad, c)
        values = trial[0, :, :, :5].double().cpu()
        local = (grad[0, :, :, :5].double() * c[0, :, :, None] / U).cpu()
        gate = ((a[0, :, :, :5].double() + 16384) / 32768).cpu()
        direct = local.clone()
        # Emulate the FP32 rounded carry and fused multiply-add on CPU, then
        # compare to a second, unrounded reference. Near cancellation the error
        # scales with the sum of magnitudes, not the final signed adjoint.
        rounded = local.float()
        absolute = local.abs()
        for i in range(l - 2, -1, -1):
            q = gate[:, i + 1]
            direct[:, i] += q * direct[:, i + 1]
            absolute[:, i] += q.abs() * absolute[:, i + 1]
            carry = (q * rounded[:, i + 1]).float()
            rounded[:, i] = (local[:, i] + carry).float()
        torch.testing.assert_close(values, rounded.double(), rtol=0, atol=0)
        nops = 2 * l
        u = 2.0**-24
        bound = absolute * (nops * u / (1 - nops * u))
        error = (values - direct).abs()
        if (error > bound + 1.0e-12).any():
            raise ArithmeticError("Adjoint exceeds forward error bound")
        if isinstance(verify, list):
            verify.append(
                {
                    "values": values.numel(),
                    "scan_outputs": y.numel(),
                    "fp32_mismatches": 0,
                    "fp64_max_abs": float(error.max()),
                    "max_bound_fraction": float((error / (bound + 1.0e-12)).max()),
                }
            )
    state = fixed.float() / (1 << 20)
    prev = torch.nn.functional.pad(state[:, :, :-1], (0, 0, 1, 0))
    high, plus = inputs(x, delta + U // 32, b, bias, curves, sp)
    low, minus = inputs(x, delta - U // 32, b, bias, curves, sp)
    dd = (high.int() - low.int()).float() * (16 / 32768) * prev + (
        plus - minus
    ).float() * (16 / (1 << 20))
    db = inputs(x, delta, torch.full_like(b, U), bias, curves, sp)[1].float() / (
        1 << 20
    )
    return a, state, dd, db


class Link(torch.autograd.Function):
    """Only delta, b and c are trainable. The input branch and skip path stay fixed."""

    @staticmethod
    def forward(ctx, dt, b, c, y, read, temporal, trace):
        ctx.temporal = temporal
        ctx.save_for_backward(read, *trace)
        return y.float() / U

    @staticmethod
    def backward(ctx, grad):
        c, a, state, dd, db = ctx.saved_tensors
        lam = reverse(a, grad, c) if ctx.temporal else grad * c[..., None] / U
        return (
            lam * dd,
            (lam * db).sum(-1),
            (grad * state).sum(-1),
            None,
            None,
            None,
            None,
        )


class WholeLink(torch.autograd.Function):
    """Extend the local adjoint with the direct and recurrent input paths."""

    @staticmethod
    def forward(ctx, x, dt, b, c, y, read, skip, du, temporal, trace):
        ctx.temporal = temporal
        ctx.save_for_backward(read, skip, du, *trace)
        return y.float() / U

    @staticmethod
    def backward(ctx, grad):
        c, skip, du, a, state, dd, db = ctx.saved_tensors
        lam = reverse(a, grad, c) if ctx.temporal else grad * c[..., None] / U
        dx = grad * (skip.reshape(1, a.size(1), 1, -1).float() / U) + lam * du
        return (
            dx,
            lam * dd,
            (lam * db).sum(-1),
            (grad * state).sum(-1),
            None,
            None,
            None,
            None,
            None,
            None,
        )
