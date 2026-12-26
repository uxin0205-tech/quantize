"""Switch site choice and cell regression separately, preserving each student's scores."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from adaptive.m04_data import Confirmation, prepare
from adaptive.m04_readout import load
from infer import IntegersOnly
from region_dev import Pose

from .m04_study import hydrated
from .protocol import read, sha, write
from .site_plan import PRIOR, SITE, WEIGHTS, validate
from .site_readout import gather, inspect
from .system_eval import LABELS, official, scoring
from .thesis_cells import digest
from .thesis_replay import paired, replay

DEST = SITE / "diagnostics"
ARMS = ("original", "site", "regression", "both")
TARGETS = ("parent", "vector")


def models():
    bank = hydrated()
    nets = {}
    for label, k in WEIGHTS.items():
        expected = read(PRIOR / "dev" / (k + ".json"))
        if expected["bank_hashes"] != {m: bank.info(m)["sha256"] for m in k.split("_")}:
            raise ValueError("Unexpected model " + label)
        nets[label] = load(bank, k)
    return nets


def cross(nets, x):
    """Change the site and/or donor of the coordinate, never the confidence."""
    ref, table = inspect(nets["w8"], x)
    out = {"w8": ref}
    for label in TARGETS:
        low, cells = inspect(nets[label], x)
        out[label] = {
            "original": low["xy"],
            "site": gather(cells, ref["selected"]),
            "regression": gather(table, low["selected"]),
            "both": ref["xy"],
            "selected": low["selected"],
            "score": low["score"],
        }
    return out


def collect(nets, batches):
    parts = {k: [] for k in nets}
    for i, x in enumerate(batches):
        if i == 0:
            with IntegersOnly() as guard:
                result = cross(nets, x)
            print("Integer operation check", guard.ops, sorted(guard.types), flush=True)
        else:
            result = cross(nets, x)
        for label, d in result.items():
            parts[label].append({k: v.cpu() for k, v in d.items()})
        if (i + 1) % 50 == 0:
            print(i + 1, "batches", flush=True)
    joined = {
        n: {k: torch.cat([p[k] for p in parts[n]]) for k in parts[n][0]} for n in parts
    }
    n = len(joined["w8"]["xy"])
    for name, net in nets.items():
        counts = net.counts.tolist()
        if any(a for a, _ in counts) or sum(b for _, b in counts) != 847872 * n:
            raise ValueError(("Unexpected scan count", name, n, counts))
    for name in TARGETS:
        t = joined[name]
        same = t["selected"] == joined["w8"]["selected"]
        if not (
            torch.equal(t["original"][same], t["site"][same])
            and torch.equal(t["regression"][same], t["both"][same])
        ):
            raise ValueError("Site intervention altered an unchanged joint")
    return joined


def effects(scores):
    a, b, c, d = (scores[k]["AP"] for k in ARMS)
    return {
        "site_only": b - a,
        "regression_only": c - a,
        "both": d - a,
        "interaction": d - b - c + a,
        "mean_site": ((b - a) + (d - c)) / 2,
        "mean_regression": ((c - a) + (d - b)) / 2,
    }


class Fixed:
    """Replay precomputed xy without invoking the backbone again."""

    def __init__(self, xy, score, counts):
        self.counts = counts
        self.xy = xy
        self.score = score
        self.n = 0

    def __call__(self, rgb):
        part = slice(self.n, self.n + len(rgb))
        self.n += len(rgb)
        return {"xy": self.xy[part], "score": self.score[part]}


def development(split):
    prepare()
    torch.manual_seed(1220)
    data = Pose() if split == "dev" else Confirmation()
    data.batches = [
        (chunk, s[j : j + len(chunk)])
        for rgb, s in data.batches
        for j in range(0, len(rgb), 16)
        for chunk in [rgb[j : j + 16]]
    ]
    nets = models()
    raw = collect(nets, (rgb for rgb, _ in data.batches))
    result = {"data": data.data, "split": split, "models": {}}
    for name in TARGETS:
        t = raw[name]
        prior = read(PRIOR / split / (WEIGHTS[name] + ".json"))
        if prior["data"] != data.data:
            raise ValueError("Data membership changed")
        scores = {}
        for k in ARMS:
            model = Fixed(t[k], t["score"], nets[name].counts)
            with TemporaryDirectory(dir=SITE) as d:
                scores[k] = data.score(model, Path(d))["metrics"]
            if model.n != data.data["crops"]:
                raise ValueError("Incomplete ground-truth box replay")
        if abs(scores["original"]["AP"] - prior["metrics"]["AP"]) > 1e-7:
            raise ValueError((name, scores, prior["metrics"]))
        result["models"][name] = {
            "scores": scores,
            "effects": effects(scores),
            "changed": int((t["selected"] != raw["w8"]["selected"]).sum()),
            "total": t["selected"].numel(),
        }
        print(split, name, scores, flush=True)
    write(DEST / (split + ".json"), result)


def formal():
    from .system_pose import inputs

    rgb, meta, crops = inputs("compact")
    if len(rgb) != 10750:
        raise ValueError("Changed detector")
    raw = collect(
        models(),
        (
            torch.from_numpy(rgb[j : j + 16].copy()).cuda()
            for j in range(0, len(rgb), 16)
        ),
    )
    poses = scoring()[2]

    def decode(xy, score):
        return poses.decode(
            None,
            "m04",
            {"xy": xy.float() / 128, "score": score.float() / 32768},
            meta["center"],
            meta["scale"],
        )

    results = {"crops": crops, "models": {}}
    for label in TARGETS:
        low, teacher, proof, pw = paired(label, "w8")
        if proof["inputs"] != crops or pw["inputs"] != crops:
            raise ValueError("Crops changed")
        for n, output, k in [(label, low, "original"), ("w8", teacher, "xy")]:
            x = raw[n]
            np.testing.assert_array_equal(x["selected"].numpy(), output["selected"])
            np.testing.assert_array_equal(decode(x[k], x["score"]), output["kp"])
        t = raw[label]
        scores = {"original": proof["scores"]}
        for arm in ARMS[1:]:
            kp = decode(t[arm], t["score"])
            np.testing.assert_array_equal(kp[..., 2], low["kp"][..., 2])
            source = digest(kp)
            from functools import partial

            scores[arm] = replay(
                DEST / "coco",
                label + "-" + arm,
                source,
                sha(LABELS),
                partial(official, d={**low, "kp": kp}, source=source),
            )
        results["models"][label] = {
            "scores": scores,
            "effects": effects(scores),
            "source": proof["outputs"],
            "teacher": pw["outputs"],
        }
    write(DEST / "coco.json", results)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "confirmation", "coco"))
    args = p.parse_args()
    validate()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.split == "coco":
        formal()
    else:
        development(args.split)


if __name__ == "__main__":
    main()
