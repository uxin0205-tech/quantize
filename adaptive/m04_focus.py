"""Calibration weights derived from frozen scan gates, token usage, and selector margins."""

import torch

from m04_integer import RD, TP, U

from .m04_trace import gather


def normalize(values):
    mean = values.mean(-1, keepdim=True)
    ratio = torch.where(mean > 0, values / mean.clamp_min(1e-20), 1.0).clamp(0.25, 4)
    return ratio / ratio.mean(-1, keepdim=True)


def regions(trace):
    """Calculate one set of calibration coefficients for each call site."""
    att = trace.att
    # Incoming joint attention measures how much a key can affect joint queries.
    incoming = [a[:, :, :17].mean((1, 2)) for a in att]
    interest = normalize(
        (incoming[0] + incoming[1] + incoming[2] + incoming[3])[:, 17:]
    )
    # Use the exact integer Softplus mass computed by the reader.
    from m04_integer import interp

    raw = trace.rows[RD + "selector.2.weight"][0].y[0, :, :, 0].reshape(-1, 17, 48)
    mass = raw.clamp_min(0) + interp(raw, trace.net.lut["mass_softplus"], 4096) + 2
    value, indices = mass.float().topk(2, -1)
    joint = normalize((value[..., 1] / value[..., 0]).square() + 0.05)
    winners = torch.zeros_like(mass, dtype=torch.float).scatter_(-1, indices, 1.0)
    pair = normalize((1 + 12 * winners).mul(joint[..., None]).flatten(1))
    info = {
        "top_gap": (1 - value[..., 1] / value[..., 0]).flatten(),
        "top_cells": indices[..., 0],
        "joint_weight": joint,
        "interest": interest,
    }
    result = {}
    for name, items in trace.rows.items():
        zone = trace.names[name]
        choices = []
        for i, (x, _, pos) in enumerate(items):
            g, n, l, _ = x.shape
            if zone == "ss2d":
                root = (
                    name.rsplit(".", 1)[0]
                    if name.endswith("_weight")
                    else name.rsplit(".", 2)[0]
                )
                scan = trace.scan_info[root]
                if name.endswith("_weight"):
                    weight = normalize(scan["gain"].permute(1, 0, 2))
                else:
                    weight = normalize(gather(scan["spatial"], pos))[None]
            elif zone == "transformer":
                if name == TP + "patch_to_embedding.weight":
                    weight = interest
                else:
                    level = int(name.split("transformer.layers.")[1].split(".")[0])
                    if l == 65:
                        # Joint vs visual balance and real visual attention mass.
                        weight = torch.cat(
                            (
                                torch.full_like(incoming[level][:, :17], 48 / 17),
                                normalize(incoming[level][:, 17:]),
                            ),
                            1,
                        )
                    elif l == 48 and level == 2:
                        weight = 2 * normalize((incoming[2] + incoming[3])[:, 17:])
                    elif l == 17:
                        # The common FFN is called twice after the image is frozen.
                        depth = level + i if ".fn.fn.net." in name else level
                        weight = normalize(incoming[depth][:, :17] + 1e-5)
                    else:
                        raise ValueError((name, l))
                if name.endswith("to_qkv.weight") and l == 48:
                    weight = weight[None]
                else:
                    weight = normalize(weight)[None]
            elif zone == "readout":
                weight = {48: interest, 17: joint, 816: pair}[l][None]
            else:
                # Prevent exceptionally energetic windows from dominating the fit.
                energy = (x.float() / U).square().mean(-1)
                weight = normalize(
                    (energy + 0.1 * energy.mean(-1, keepdim=True) + 1e-8).rsqrt()
                )
            if weight.shape not in ((1, n, l), (g, n, l)):
                raise ValueError((name, x.shape, weight.shape))
            choices.append(weight)
        result[name] = choices
    return result, info


def qkv_metric(trace):
    """Frozen-attention reconstruction metric, one block per projection role.

    For a given query and head, p is the attention vector and X are inputs.
    K uses X' (diag(p) - pp') X, i.e. sensitivity of relative logits.
    V uses X' pp' X for propagation through the actual attention mixture.
    Q is weighted by the p-weighted variance of observed keys. A reused
    visual key/value contributes for both calls. Cross terms between
    different layers' weights are omitted when the keys are shared.
    """

    def view(i):
        return TP + f"transformer.layers.{i}.0.fn.fn.to_qkv.weight"

    out = {}
    for i, a in enumerate(trace.att):
        name = view(i)
        rows = trace.rows[name]
        x = rows[-1].x[0].float() / U
        kk = rows[-1].y[0, ..., 256:512]
        if i >= 2:
            mem = trace.rows[view(2)][0]
            kk = torch.cat((kk, mem.y[0, ..., 256:512]), 1)
        ks = kk.float().reshape(len(x), -1, 8, 32).transpose(1, 2) / U
        var = (a @ ks.square().sum(-1, keepdim=True)).squeeze(-1) - (
            a @ ks
        ).square().sum(-1)
        qweight = var.clamp_min(0).mean(1)

        def gram(z):
            v = z.flatten(0, -2)
            return v.T @ v

        def kv(z, prob):
            total = gram(z * prob.sum((1, 2)).clamp_min(0).sqrt()[..., None])
            vv = gram(prob @ z[:, None])
            return total - vv, vv

        q = gram(x * qweight.sqrt()[..., None])
        if i < 2:
            k, v = kv(x, a)
        elif i == 2:
            k, v = kv(torch.cat((x, rows[0].x[0].float() / U), 1), a)
        else:
            k, v = kv(x, a[..., :17])
            km, vm = kv(trace.rows[view(2)][0].x[0].float() / U, a[..., 17:])
            out[view(2)][1] += km
            out[view(2)][2] += vm
        out[name] = torch.stack((q, k, v))
    return out
