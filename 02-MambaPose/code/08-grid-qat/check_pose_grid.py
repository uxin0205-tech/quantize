"""CPU conformance test against actual 06 weight banks, no synthetic AP inputs."""

import math
from types import SimpleNamespace

import numpy as np
import torch

from bitstorage import decode_groups
from final06.method_sweep import bank_for
from final06.protocol import BASE

from .pose_grid import Matrix
from .pose_plan import START, ZONES, policy


def fixture(bank, k, base, ref, arm):
    e = bank.entries[k]
    shape = e["shape"]
    data = decode_groups(base[k], math.prod(shape))
    n = shape[0] if len(shape) == 3 else 1
    layers = [
        SimpleNamespace(q=a.clone(), mul=b.clone(), shift=int(data["shift"][0]) + 4)
        for a, b in zip(
            torch.from_numpy(data["grid"]).chunk(n),
            torch.from_numpy(data["mult"]).chunk(n),
            strict=True,
        )
    ]
    return Matrix(e, bank.matrices[k], layers, base[k], ref[k], policy(arm))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1227)
    bank = bank_for("m04", [*START.values(), BASE])
    ref = bank.components(BASE)
    for family, arm in (("u", "uj"), ("d", "db")):
        parent = bank.components(START[family])
        parameters = groups = active = 0
        for k, z in bank.matrices.items():
            if z not in ZONES:
                continue
            x = fixture(bank, k, parent, ref, arm)
            encoded = x.packed()
            if encoded.keys() != parent[k].keys() or any(
                not np.array_equal(v, parent[k][a]) for a, v in encoded.items()
            ):
                raise ValueError(("Unequal start", k))
            w = x.activate()
            if x.unit.numel() > 1:
                shuffled = fixture(bank, k, parent, ref, "dr")
                assert torch.equal(shuffled.initial, x.initial) and torch.equal(
                    shuffled.activate(), w
                )
                assert torch.equal(
                    shuffled.unit.flatten(), x.unit.flatten().roll(x.q0.numel() // 2)
                )
                assert not torch.equal(shuffled.unit, x.unit)
            (w * torch.randn_like(w)).sum().backward()
            for v in (x.scale, x.change):
                if (
                    v.grad is None
                    or not v.grad.count_nonzero()
                    or not torch.isfinite(v.grad).all()
                ):
                    raise ValueError(("No or invalid gradients", k))
            with torch.no_grad():
                x.change.add_(0.6)
                x.scale.fill_(0.09)
                x.packed()
                stats = x.metric()
                assert stats["changed_codes"] and stats["changed_values"]
            parameters += x.q0.numel()
            groups += x.m0.numel()
            active += 1
        assert (parameters, groups, active) == (12994160, 254672, 53)
        print(
            arm,
            parameters,
            groups,
            active,
            "initial bytes, directions, controls, gradient and rewrite OK",
        )


if __name__ == "__main__":
    main()
