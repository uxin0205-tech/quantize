"""Compile the pinned operator approximations and spatial routes to integer tables, offline only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from archive import HERE, model, setup_env


@torch.inference_mode()
def main(dest, case):
    setup_env("m04")
    net = model("m04", HERE / "runs/m04" / case)
    from allocation.runtime import ACTIVE, BODY, CURRENT, Mode, old
    from backbone_dse.models.exploration import es_pack
    from scan_study.portable import blocks

    m = net.model
    tp = m.base.head.tokenpose
    assert tp.transformer.layers[0][0].fn.fn.scale == 32**-0.5
    assert m.base.data_preprocessor._channel_conversion
    tables = {}

    def put(key, values, frac=13):
        z = torch.round(values * (1 << frac))
        if not torch.isfinite(z).all() or (z.abs().max() > 32768):
            raise ValueError((key, z.min(), z.max()))
        tables[key] = z.clamp(-32768, 32767).short().flatten().cpu().numpy()

    # Capture the actual residual. The input to a runtime table is |Q13| with
    # linear interpolation between adjacent nodes. No FP coefficients survive.
    t = torch.arange(-2048, 2049, device="cuda").float() / 256
    context = CURRENT.set(m.spec), BODY.set(m.cfg), ACTIVE.set((m.policy, None))
    try:
        with Mode(m.cfg, m.spec, m.composite, m.allocation):
            for name, layer in net.named_modules():
                if isinstance(layer, (torch.nn.GELU, torch.nn.SiLU)):
                    put(name, layer(t.contiguous()) - torch.relu(t))
    finally:
        ACTIVE.reset(context[2])
        BODY.reset(context[1])
        CURRENT.reset(context[0])
    h = m.config["head"]
    vals = torch.arange(-4096, 4097, device="cuda").float() / 256
    for key in (
        "mass_softplus",
        "variance_softplus",
        "mu_tanh",
        "cross_tanh",
        "offset_tanh",
        "score_sigmoid",
    ):
        kind = key.split("_")[-1]
        z = getattr(old, kind)(
            vals, h[key], m.spec["softplus" if kind == "softplus" else "tanh"]
        )
        put(
            key,
            z - vals.relu() if kind == "softplus" else z,
            15 if kind != "softplus" else 13,
        )
    put("exp", old.exponential(vals[:4097], m.spec["exp"]), 15)
    for idx, op in enumerate(blocks(m).values()):
        g, inner, rank = op.dt_projs_weight.shape
        h, w = [(32, 24), (16, 12), (16, 12), (8, 6)][idx]
        positions = (
            torch.arange(h * w, device="cuda")
            .float()
            .reshape(1, 1, h, w)
            .expand(1, inner, h, w)
            .contiguous()
        )
        packed = es_pack(positions) if idx == 0 else op._deploy_pack.apply(positions)
        assert packed.shape[1:3] == (g, inner) and torch.equal(
            packed, packed[:, :, :1].expand_as(packed)
        )
        order = packed[0, :, 0].short()
        if idx == 0:
            assert torch.equal(
                order.flatten().sort().values, torch.arange(h * w, device="cuda")
            )
        else:
            assert torch.equal(
                order.sort(1).values, torch.arange(h * w, device="cuda").expand(g, -1)
            )
            got = op._deploy_merge.apply(packed.view(1, g, inner, h, w))
            assert torch.equal(got.view_as(positions), g * positions)
        tables[f"order{idx}"] = order.cpu().numpy()
        print(
            "SS2D",
            idx,
            tuple(order.shape),
            rank,
            getattr(op, "_deploy_pack", None),
            flush=True,
        )
    # Deduplicate repeated GELU, SiLU or head tables.
    keys, unique = {}, {}
    for name, v in tables.items():
        for k, candidate in unique.items():
            if np.array_equal(v, candidate):
                keys[name] = k
                break
        else:
            keys[name] = k = f"lut{len(unique)}"
            unique[k] = v
    dest.mkdir(exist_ok=False, parents=True)
    np.savez(dest / "tables.npz", **unique)
    with np.load(dest / "tables.npz", allow_pickle=False) as check:
        for k, v in tables.items():
            assert check[keys[k]].dtype == np.int16 and np.array_equal(
                v, check[keys[k]]
            )
    (dest / "sites.json").write_text(json.dumps(keys, indent=2))
    print(
        "tables",
        len(tables),
        "unique",
        len(unique),
        "bytes",
        sum(v.nbytes for v in unique.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("runs/m04/tables"))
    p.add_argument("--case", default="clean8")
    args = p.parse_args()
    main(args.dest, args.case)
