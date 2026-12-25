"""Multiplier-only QAT with a matched, spatially weighted feature experiment."""

import argparse
from typing import ClassVar

import torch

from m04_integer import U
from region_layout import read

from .dev import BASE
from .m04_data import fit_crops, prepare, receipt
from .m04_local import Reader, teacher
from .m04_qat import optimize
from .m04_readout import load
from .scale6_data import ROOT, ScaleBank, child, decoding
from .scale6_design import SIZES, jobs
from .scale6_fit import verify_fit
from .scale6_nested import validate


class PositionLoss:
    config: ClassVar[dict] = {
        "sites": ["backbone", "memory"],
        "relative_error_per_site": 0.25,
        "uniform": 0.5,
        "centers": 48,
    }

    @torch.no_grad()
    def __init__(self, bank, crops, ref):
        net = load(bank, BASE)
        reader = Reader(net, bank, False)
        n = sum(map(len, crops))
        self.f = torch.empty((n, 48, 768), device="cuda", dtype=torch.int32)
        self.m = torch.empty((n, 48, 256), device="cuda", dtype=torch.int32)
        start = 0
        for i, x in enumerate(crops):
            feat = net.backbone(x.cuda())
            tokens, mem = net.transformer(feat)
            idx = slice(start, start + len(x))
            if feat.dtype != self.f.dtype or mem.dtype != self.m.dtype:
                raise TypeError("Feature dtype mismatch")
            self.f[idx].copy_(feat.view(len(x), 48, 768))
            self.m[idx].copy_(mem)
            if i in (0, len(crops) - 1):
                q, v, mass, score = reader.compare(tokens, mem)
                p = mass / mass.sum(-1, keepdim=True)
                if not all(
                    torch.equal(a[idx], b)
                    for a, b in zip(ref, (q, v, p, score), strict=True)
                ):
                    raise ValueError("Teacher targets do not match intermediate sites")
            start += len(x)
        if int(net.counts[:, 0].sum()) or start != n:
            raise ValueError("Incomplete reference paths")
        probs, confidence = ref[2:]
        spatial = (probs * confidence[:, :, None]).sum(1)
        totals = spatial.sum(-1, keepdim=True)
        attention = torch.where(totals > 0, spatial / totals.clamp_min(1e-12), 1 / 48)
        self.w = (attention * 24 + 0.5).unsqueeze(-1)
        if not torch.isfinite(self.w).all() or not torch.allclose(
            self.w.mean(1), torch.ones_like(self.w[:, 0]), rtol=1e-5
        ):
            raise ValueError("Uneven feature weighting")
        print(
            "Teacher sites",
            len(crops),
            self.w.min().item(),
            self.w.max().item(),
            flush=True,
        )

    def __call__(self, features, memory, index):
        w = self.w[index]

        def relative(out, ref):
            target = ref[index].float() / U
            delta = out.reshape_as(target) - target
            return (w * delta.square()).mean() / (w * target.square()).mean().clamp_min(
                1e-12
            )

        return self.config["relative_error_per_site"] * (
            relative(features, self.f) + relative(memory, self.m)
        )


def main(size):
    verify_fit()
    if size in ("inherit", "large"):
        validate()
    if (ROOT / "finalists.json").is_file():
        raise ValueError("Calibration closed")
    prepare()
    bank = ScaleBank()
    n = 8192 if size == "large" else 2048
    path = bank.root / f"fit_1221_{n}_plain.json"
    expected = read(path)
    samples, info = fit_crops(n, 1221, True)
    if expected != info:
        raise ValueError("Must reuse the original people and crops")
    target = teacher(bank, samples)
    pixels = torch.cat(samples).cuda()
    results = {}
    with decoding():
        for prefix, student in jobs(size).items():
            aux = PositionLoss(bank, samples, target) if prefix == "qr" else None
            k = optimize(
                bank, student, prefix, "v", 8, pixels, target, info, 32, auxiliary=aux
            )
            if k != child(prefix):
                raise ValueError("Unknown student")
            results[prefix] = k
            print("Calibrated", prefix, k, flush=True)
    receipt(ROOT / f"tuned_{size}.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=tuple(SIZES))
    main(p.parse_args().size)
