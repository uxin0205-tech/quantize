"""Layer reconstruction on held-out images. Compare the same sites, activations and teacher."""

from collections import Counter
from contextlib import ExitStack

import numpy as np
import torch
from torch.nn.functional import pad

from adaptive.data import batches_for, inputs_manifest
from adaptive.grids import decode
from adaptive.storage import Bank
from adaptive.survey import Spatial
from final06.protocol import read, sha, write
from pack_model import fold_norms, release

from .baseball import locations
from .calibrate import CAL, VERSIONS, local_bank
from .labels import ORIGINAL, reference

ZONES = {"backbone": 54, "neck": 42, "detect": 24}
CONTROLS = {
    "backbone": ("w8", "p6"),
    "neck": ("w8", "w4", "lsq4", "sd4", "lssd4", "g4", "p4"),
    "detect": ("w8",),
}
METHODS = {
    "backbone": ("t7",),
    "neck": ("f4", "j4", "n4", "h4", "t4"),
    "detect": ("t6", "t7"),
}


def feature_samples(x, layer, positions):
    kh, kw = layer.kernel_size
    sy, sx = layer.stride
    py, px = layer.padding
    if layer.padding_mode != "zeros" or layer.dilation != (1, 1):
        raise ValueError("Unexpected convolution")
    if py or px:
        x = pad(x, (px, px, py, py))
    x = x.unfold(2, kh, sy).unfold(3, kw, sx)
    i, j, k = positions
    return x[i, :, j, k].reshape(len(i), layer.groups, -1).transpose(0, 1)


def affine(x, weight, bias):
    groups, n, _ = x.shape
    w = weight.reshape(groups, weight.size(0) // groups, -1)
    y = torch.bmm(x, w.transpose(-1, -2)).transpose(0, 1).reshape(n, -1)
    return y if bias is None else y + bias


def recover(fields, like):
    if "fixed" in fields:
        a = torch.from_numpy(fields["fixed"]).to(like.device).float()
        return a.reshape_as(like) * 2.0 ** (-int(fields["shift"].item()))
    q, step, _ = decode(fields, like)
    return (q * step).reshape_as(like)


def model_rows(zone, archive, replay, correct):
    for method in CONTROLS[zone]:
        yield method, archive.data(method)
    for method in METHODS[zone]:
        for name, bank in (
            ("archive", archive),
            ("replay", replay),
            ("correct", correct),
        ):
            yield name + "_" + method, bank.data(method)


class Errors(Spatial):
    def __init__(self, net, archive, replay, correct):
        super().__init__(seed=1222)
        self.inputs = {}
        self.records = {}
        self.visits = Counter()
        self.stats = {}
        self.counts = Counter()
        for k, z in archive.matrices.items():
            if z not in ZONES:
                continue
            name = archive.entries[k]["name"][:-7]
            layer = net.get_submodule(name)
            bias = archive.names.get(name + ".bias")
            if (bias is None) != (layer.bias is None):
                raise ValueError("Bias coverage")
            rows = {}
            for method, parts in model_rows(z, archive, replay, correct):
                if k not in parts:
                    raise ValueError(name)
                w = recover(parts[k], layer.weight)
                delta_b = None
                if bias is not None:
                    field = parts[bias] if bias in parts else archive.data("w8")[bias]
                    delta_b = recover(field, layer.bias) - layer.bias
                rows[method] = (w - layer.weight, delta_b)
            self.inputs[name] = (layer, rows)
            self.records[name] = (z, tuple(rows))
            self.stats[name] = []
            self.counts[z] += 1
        if self.counts != ZONES:
            raise ValueError("Wrong layer count")

    def hook(self, name, layer, x, y):
        indices = self.positions(*y.shape[-2:], x.device)
        inp = feature_samples(x, layer, indices)
        i, j, k = indices
        expected = y[i, :, j, k]
        restored = affine(inp, layer.weight, layer.bias)

        def energy(v):
            return v.square().sum(-1).reshape(2, self.batch, self.n).sum(-1)

        truth = energy(expected)
        values = [truth, energy(restored - expected)]
        for dw, db in self.inputs[name][1].values():
            values.append(energy(affine(inp, dw, db)))
        self.stats[name].append(torch.stack(values))
        self.visits[name] += 1

    def attach(self, stack):
        for name, (layer, _) in self.inputs.items():

            def call(layer, args, result, name=name):
                self.hook(name, layer, args[0], result)

            stack.callback(layer.register_forward_hook(call).remove)

    def results(self, n):
        if set(self.visits.values()) != {self.calls} or set(self.visits) != set(
            self.inputs
        ):
            raise ValueError("Incomplete feature collection")
        output = {}
        for name, values in self.stats.items():
            zone, methods = self.records[name]
            a = torch.cat(values, dim=-1).cpu().double().numpy()
            if a.shape != (2 + len(methods), 2, n) or not np.isfinite(a).all():
                raise ValueError("Invalid reconstruction")
            total = a.sum(-1)
            if (total[0] <= 0).any() or (total[1] / total[0]).max() > 1e-8:
                raise ValueError(("Sampled outputs differ", name, total[:2]))
            output[name] = {
                "zone": zone,
                "reference": total[0].tolist(),
                "check": (total[1] / total[0]).tolist(),
                "errors": {
                    m: e.tolist() for m, e in zip(methods, total[2:], strict=True)
                },
            }
        return output


def inputs():
    if sha(ORIGINAL) != read(CAL / "labels.json")["annotations_sha256"]:
        raise ValueError("COCO source changed")
    items, record = inputs_manifest(128, 1222)
    ids = {int(p.stem) for p, _, _ in items["person"]}
    people = reference(ids)
    if len(ids) != 128 or sum(map(len, people.values())) != 534:
        raise ValueError("Holdout changed")
    # This order is the original COCO annotation order, shared by all methods.
    return [(p, None, people[int(p.stem)]) for p, _, _ in items["person"]], record


def aggregate(layers):
    rows = []
    for z, n in ZONES.items():
        group = [x for x in layers.values() if x["zone"] == z]
        if len(group) != n:
            raise ValueError(z)
        for method in group[0]["errors"]:
            mse = np.stack(
                [np.array(item["errors"][method]) / item["reference"] for item in group]
            )
            p = 100 * np.sqrt(mse.mean(0))
            rows.append(
                {
                    "zone": z,
                    "layers": n,
                    "method": method,
                    "global_nrmse_pct": float(p[0]),
                    "person_nrmse_pct": float(p[1]),
                }
            )
    return rows


@torch.inference_mode()
def run():
    torch.manual_seed(1222)
    with locations():
        archive = Bank("s16")
        model, digest, _ = release("s16")
        if (
            digest != archive.header["release_or_addon_sha256"]
            or fold_norms(model) != archive.header["folded_bn"]
        ):
            raise ValueError("Different teacher")
        images, record = inputs()
        observer = Errors(model, archive, *[local_bank(v) for v in VERSIONS])
        count = 0
        with ExitStack() as st:
            observer.attach(st)
            for x, boxes, _ in batches_for("person", images):
                observer.begin("person", x.shape[-2:], boxes)
                model(x.float() / 255, task="detect")
                count += len(x)
                print("diagnostic", count, flush=True)
        if count != 128:
            raise ValueError("Missing images")
        layers = observer.results(count)
    summary = aggregate(layers)
    report = {
        "input": record["image_digest"],
        "annotations": sha(ORIGINAL),
        "teacher": digest,
        "sources": {v: sha(CAL / v / "results.json") for v in VERSIONS},
        "images": count,
        "per_image_per_view": observer.n,
        "views": ["global", "person"],
        "layers": layers,
        "summary": summary,
        "definition": "100 * sqrt(mean over layers(sum(error^2)/sum(teacher^2))). Same pre-activation teacher inputs. Bias included.",
    }
    write(CAL / "local.json", report)
    for item in summary:
        print(item)


def test():
    """Compare sampled affine products and weight differences with direct convolutions."""
    torch.manual_seed(1222)
    xy = Spatial(seed=1222, per_image=7)
    x = torch.randn((3, 6, 34, 29))
    xy.begin("person", x.shape[-2:], [[(14.0, 15.0, 12.0, 10.0, 0)]] * 3)
    for groups, k, s, has_bias in ((1, 1, 1, False), (2, 3, 2, True), (6, 5, 1, True)):
        f = torch.nn.Conv2d(
            6, 12, k, stride=s, padding=k // 2, groups=groups, bias=has_bias
        )
        g = torch.nn.Conv2d(
            6, 12, k, stride=s, padding=k // 2, groups=groups, bias=has_bias
        )
        truth = f(x)
        idx = xy.positions(*truth.shape[-2:], x.device)
        i, j, l = idx
        a = feature_samples(x, f, idx)
        db = g.bias - f.bias if has_bias else None
        restored = affine(a, f.weight, f.bias)
        residual = affine(a, g.weight - f.weight, db)
        torch.testing.assert_close(restored, truth[i, :, j, l])
        torch.testing.assert_close(residual, (g(x) - truth)[i, :, j, l])
    print(
        "Sampled convolution matched full convolution for dense, grouped and depthwise cases"
    )


if __name__ == "__main__":
    test()
