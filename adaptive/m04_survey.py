"""Estimate full input moments and causal/attention diagnostics from M04 INT8 operands."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from infer import network
from m04_integer import U
from pack_model import materialize_m04, release
from region_layout import read, source, write
from weight_grid import span

from .data import digest
from .m04_data import TAG, fit_crops, prepare
from .m04_focus import qkv_metric, regions
from .m04_trace import Capture
from .storage import Bank
from .survey import as_fixed


def summarize(v):
    a = torch.cat(v).cpu().numpy()
    return {
        "count": len(a),
        "mean": float(a.mean()),
        "p05_50_95_99": np.percentile(a, [5, 50, 95, 99]).tolist(),
    }


def fractions(info, values):
    for key, record in info.items():
        x = record["gain"]
        a = record["alpha"]
        c = record["c2"]
        s = key.split(".layers.")[1].split(".op")[0] + "/"
        values[s + "alpha"].append(a.flatten())
        values[s + "close_to_one"].append((a > 0.99).float().mean(-1).flatten())
        values[s + "future_share"].append(
            ((x - c).sum(-1) / x.sum(-1).clamp_min(1e-10)).flatten()
        )
        values[s + "gain_persistence"].append(
            (x.sum(-1) / c.sum(-1).clamp_min(1e-10)).flatten()
        )
        values[s + "gain_cv"].append(
            (x.std(-1) / x.mean(-1).clamp_min(1e-10)).flatten()
        )


def weights(bank, named):
    result = {}
    for key, zone in bank.matrices.items():
        name = bank.entries[key]["name"]
        w = named[name]
        d = span(w, name, TAG)
        x = w.float().reshape(-1, d)
        rms = x.square().mean(1).sqrt().clamp_min(1e-16)
        z = x.abs() / rms[:, None]
        q = torch.quantile(rms, torch.tensor([0.05, 0.95], device=x.device))
        result[name] = {
            "zone": zone,
            "count": x.numel(),
            "span": d,
            "abs_lt_025rms": int((z < 0.25).sum()),
            "abs_gt_3rms": int((z > 3).sum()),
            "zeros": int((x == 0).sum()),
            "rms_95_05": float(q[1] / q[0]),
        }
    return result


class Accumulate:
    def __init__(self, bank):
        self.bank = bank
        self.views = {}
        self.qkv = {}
        self.info = defaultdict(list)

    def collect(self, trace, answer):
        importance, extra = regions(trace)
        rel = extra["top_gap"]
        self.info["mass_gap"].append(rel)
        self.info["close_pair"].append((rel < 0.1).float())
        self.info["interest"].append(extra["interest"].flatten())
        if not torch.equal(extra["top_cells"], answer["selected"].long()):
            # torch.topk can order ties differently than argmax.
            bad = (extra["top_cells"] != answer["selected"].long()).flatten()
            if (rel[bad] > 0).any():
                raise ValueError("Incorrect top-two attribution")
        fractions(trace.scan_info, self.info)
        for i, a in enumerate(trace.att):
            self.info[f"attention{i}/to_visual"].append(
                a[:, :, :17, 17:].sum(-1).flatten()
            )
            self.info[f"attention{i}/top_mass"].append(a[:, :, :17].amax(-1).flatten())
        for name, h in qkv_metric(trace).items():
            k = self.bank.names[name]
            if k in self.qkv:
                self.qkv[k] += h
            else:
                self.qkv[k] = h
        for name, rows in trace.rows.items():
            key = self.bank.names[name]
            for item, weight in zip(rows, importance[name], strict=True):
                x = item.x.flatten(1, 2).float() / U
                self.info[key + "/rms"].append(
                    x.square()
                    .mean(-1)
                    .sqrt()
                    .flatten()[:: max(1, x.shape[0] * x.shape[1] // 1024)]
                )
                for label, w in (
                    ("flat", None),
                    ("focus", weight),
                    ("roll", weight.roll(weight.shape[-1] // 2, -1)),
                ):
                    if w is None:
                        z = x
                        count = x.new_full((x.shape[0],), x.size(1))
                    else:
                        coeff = w.flatten(1, 2)
                        z = x * coeff[..., None]
                        count = coeff.sum(-1).expand(len(x))
                    gram = x.transpose(1, 2) @ z
                    sums = z.sum(1)
                    idx = (key, label)
                    if idx not in self.views:
                        self.views[idx] = [gram, sums, count.clone()]
                    else:
                        prev = self.views[idx]
                        prev[0] += gram
                        prev[1] += sums
                        prev[2] += count

    def dump(self, folder, trace, record):
        fixed = {}
        worst = 0
        for (key, label), (gram, sums, n) in self.views.items():
            mu = sums / n[:, None]
            h = gram / n[:, None, None]
            for kind, v in (("H", h), ("mu", mu)):
                name = key + "_" + label + "_" + kind
                fixed[name], fixed[name + "_e"], err = as_fixed(v)
                worst = max(worst, err)
        for key, gram in self.qkv.items():
            name = key + "_qkv"
            fixed[name], fixed[name + "_e"], err = as_fixed(gram)
            worst = max(worst, err)
        if len(self.views) != 3 * len(self.bank.matrices) or len(self.qkv) != 4:
            raise ValueError("Incomplete covariance")
        output = folder / (record["mode"] + ".npz")
        np.savez(output, **fixed)
        recodes = {}
        for name, (ne, ns, c) in trace.qsteps.items():
            recodes[self.bank.names[name]] = {
                "values": ne,
                "scales": ns,
                **dict(
                    zip(("overflow", "max_scale", "end_code"), c.tolist(), strict=True)
                ),
            }
        return {
            "file_bytes": output.stat().st_size,
            "sha256": digest(output),
            "input_sha256": record["input_sha256"],
            "source_images": record["images"],
            "max_relative_cache_error": worst,
            "recode": recodes,
            "stats": {k: summarize(v) for k, v in self.info.items()},
        }


@torch.no_grad()
def main(n, seed):
    prepare()
    bank = Bank(TAG)
    path = bank.root / f"moments_{seed}"
    if path.exists() or (bank.root / "locked.json").exists():
        raise FileExistsError("Existing experiment")
    if read(bank.root / "probe.json")["coverage"] != len(bank.matrices):
        raise ValueError("Observer coverage")
    net = network(source(TAG))[1]
    info = {"seed": seed, "n": n, "teacher": bank.hashes["w8"], "data": {}}
    with TemporaryDirectory(dir=bank.root) as tmp:
        dest = Path(tmp) / "cache"
        dest.mkdir()
        paired = None
        for plain in (False, True):
            crops, data = fit_crops(n, seed, plain)
            if paired and paired != data["ids"]:
                raise ValueError("Mismatched samples")
            paired = data["ids"]
            cache = Accumulate(bank)
            with Capture(net, bank, outputs=True, seed=seed) as trace:
                for i, x in enumerate(crops):
                    answer = trace.run(x.cuda())
                    cache.collect(trace, answer)
                    if i == 0 or (i + 1) % 4 == 0:
                        print(
                            data["mode"],
                            i + 1,
                            len(crops),
                            torch.cuda.max_memory_allocated(),
                            flush=True,
                        )
                report = cache.dump(dest, trace, data)
                info["data"][data["mode"]] = report
                print(
                    data["mode"],
                    report["file_bytes"],
                    report["stats"]["close_pair"],
                    flush=True,
                )
            del trace, cache
        info["scans"] = net.counts.tolist()
        if net.counts[:, 0].sum() or int(net.counts[:, 1].sum()) != 2 * n * 847872:
            raise ValueError(("Scan totals", info["scans"]))
        model, sha, _ = release(TAG)
        if sha != bank.origin.meta["source_sha256"]:
            raise ValueError("Changed origin")
        materialize_m04(model)
        info["weights"] = weights(bank, dict(model.named_parameters()))
        info["source"] = sha
        write(dest / "summary.json", info)
        dest.rename(path)
        print("M04", len(info["weights"]), net.counts.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1220)
    p.add_argument("--n", type=int, default=384)
    args = p.parse_args()
    main(args.n, args.seed)
