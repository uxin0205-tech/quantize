"""Check observer layouts independently of Triton before collecting M04 moments."""

import torch

from archive import setup_env
from infer import digest, example, network
from region_layout import source

from .m04_data import TAG, receipt
from .m04_trace import Capture
from .storage import Bank


def check(trace, bank):
    sizes = {}
    for k in bank.matrices:
        name = bank.entries[k]["name"]
        expected = bank.entries[k]["shape"]
        if name.endswith(".weight"):
            layers = [trace.orig_layers[name[:-7]]]
        else:
            key, suffix = name.rsplit(".", 1)
            col = {"x_proj_weight": 0, "dt_projs_weight": 1}[suffix]
            layers = [pair[col] for pair in trace.orig_scans[key][3]]
        fields = []
        for layer in layers:
            mult = layer.mul.long().view(-1, 1)
            w = layer.q.long() * torch.where(mult < 0, -mult, mult * 16)
            fields.append((w.reshape(layer.n, -1), layer.bias))
        shift = layers[0].shift
        for item in trace.rows[name]:
            x, y, _ = item
            g, _, l, c = x.shape
            out = y.shape[-1]
            if g * c * out != torch.Size(expected).numel() or x.dtype != torch.int32:
                raise ValueError((name, g, c, out, expected))
            weights = torch.cat([w for w, _ in fields]).view(g, out, c)
            bias = torch.cat([v for _, v in fields]).view(g, out)
            pos = torch.linspace(0, l - 1, 4, device=x.device).long()
            val = x[:, 0, pos]
            expected_y = (
                (val.long()[:, :, None, :] * weights[:, None]).sum(-1) + bias[:, None]
            ) >> shift
            if not torch.equal(expected_y, y[:, 0, pos].long()):
                raise ValueError(
                    (
                        "Layout mismatch",
                        name,
                        x.shape,
                        (expected_y - y[:, 0, pos]).abs().max(),
                    )
                )
            sizes.setdefault(k, []).append(
                {"x": list(x.shape), "y": list(y.shape), "checked": expected_y.numel()}
            )
    return sizes


@torch.inference_mode()
def main():
    setup_env(TAG)
    bank = Bank(TAG)
    net = network(source(TAG))[1]
    x = example(TAG)
    before = net(x)
    with Capture(net, bank, outputs=True) as trace:
        actual = trace.run(x)
        if digest(before) != digest(actual):
            raise ValueError("Observer changed graph")
        rows = check(trace, bank)
        for a in trace.att:
            if not torch.allclose(a.sum(-1), torch.ones_like(a[..., 0]), atol=2e-6):
                raise ValueError("Attention normalization")
        points = sum(w["checked"] for r in rows.values() for w in r)
        doc = {
            "output": digest(actual),
            "coverage": len(rows),
            "exact_values": points,
            "rows": rows,
        }
        receipt(bank.root / "probe.json", doc)
        print(
            "M04 trace",
            len(rows),
            points,
            [list(a.shape) for a in trace.att],
            flush=True,
        )
    if digest(net(x)) != digest(before):
        raise ValueError("Observer not detached")


if __name__ == "__main__":
    main()
