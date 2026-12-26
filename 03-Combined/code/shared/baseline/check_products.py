"""Cross-check GPU quantization, coefficient shifts and actual integer products against CPU INT64."""

import argparse
from pathlib import Path

import torch

from integer_ops import F, Origin, Product, recode, rshift


def compare(source, name, x, width=8, stride=1, depth=False):
    op = Product(source, name, width, stride=stride, depth=depth)
    z = x.unflatten(-1, (-1, width)).long()
    s = ((z.abs().amax(-1, keepdim=True) + 126) // 127).clamp(1, 32767)
    q = z.abs() // s
    twice = (z.abs() - q * s) * 2
    q = (q + ((twice > s) | ((twice == s) & ((q & 1) == 1)))).clamp_max(127) * z.sign()
    values, steps = recode(x.cuda(), width)
    assert torch.equal(values.cpu(), q.flatten(-2).char())
    assert torch.equal(steps.cpu(), s.squeeze(-1).short())
    got = op.codes(values, steps).cpu()
    x = (q * s).flatten(-2)
    w, f = source.take(name + ".weight")
    assert op.frac == f
    w = w.cpu().long()
    if len(x.shape) == 4:
        p = op.padding
        x = torch.nn.functional.pad(x, (0, 0, p, p, p, p))
        patches = x.unfold(1, op.r, stride).unfold(2, op.r, stride)
        if depth:
            ref = (patches * w[:, 0]).sum((-1, -2))
        else:
            ref = patches.flatten(-3) @ w.flatten(1).T
    else:
        ref = x @ w.T
    if name + ".bias" in source.raw:
        ref += source.take(name + ".bias", F + f).cpu()
    ref = rshift(ref, f)
    if not torch.equal(ref, got):
        raise AssertionError((name, (got - ref).abs().max().item()))
    print("exact", name, list(got.shape), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("s16", "m04"))
    args = p.parse_args()
    tag = args.model
    torch.set_num_threads(2)
    torch.manual_seed(1219)

    def ints(*shape):
        x = torch.randint(-300000, 300001, shape, dtype=torch.int32)
        x.flatten()[:8] = torch.tensor([0, 1, 3, -3, 5, 254, -254, -7])
        return x

    if tag == "s16":
        src = Origin(Path("runs/s16/data8"), tag)
        compare(src, "graph.model.0.conv", ints(3, 17, 19, 3), width=1, stride=2)
        compare(src, "graph.model.1.conv", ints(3, 17, 19, 64), stride=2)
        compare(src, "graph.model.2.cv1.conv", ints(2, 13, 9, 128))
        compare(
            src, "graph.model.10.m.0.attn.pe.conv", ints(2, 11, 12, 256), depth=True
        )
        compare(src, "graph.model.23.pose_head.one2one_cv3.1.2", ints(2, 19, 9, 256))
        compare(src, "graph.model.20.conv.spatial", ints(1, 8, 8, 512), stride=2)
    else:
        src = Origin(Path("runs/m04/clean8"), tag)
        compare(src, "model.student.local", ints(3, 17, 256), 16)
        compare(src, "model.student.delta", ints(3, 17, 224), 16)
        compare(
            src,
            "model.model.base.backbone.layers.1.blocks.0.op.conv2d",
            ints(2, 11, 12, 384),
            16,
            depth=True,
        )
        compare(
            src,
            "model.model.base.head.tokenpose.transformer.layers.0.0.fn.fn.to_qkv",
            ints(2, 65, 256),
            16,
        )


if __name__ == "__main__":
    main()
