"""Screen one MambaPose activation at a time using COCO train2017 crops only.

Select one resolution-independent exception list. No evaluation AP or validation
boxes are read here. The old input-only A8 network supplies reference predictions.
"""

import gc
import sys
from pathlib import Path

import act_plan as p
import numpy as np
import variants as v
from sweep_det import evidence
from sweep_pose import BATCH

FIT = 1024
CHECK = 448
RANK_BITS = (5, 4)
TEST_BITS = (7, 6, 5, 4)
CAP = 0.05
LIMIT = 4
DESIGN = v.CAL / "design.json"
ROOT = p.ENGINE / "runs/final06/thesis/coordinates/inputs"
RGB = ROOT / "seed-1221.npz"


def split():
    from final06.system_eval import LABELS

    index = p.ENGINE / "runs/final06/study27/pose/protocol.json"
    hashes = p.read(index)["inputs"]["1221"]
    manifest = ROOT / "fit_1221_2048_plain.json"
    receipt = ROOT / "seed-1221.json"
    prior = p.ENGINE / "runs/m04/adaptive/fit_1220_384_plain.json"
    data = p.read(manifest)
    assert p.sha(manifest) == hashes["manifest"] and p.sha(RGB) == hashes["cache"]
    assert p.sha(receipt) == hashes["receipt"]
    assert data["input_sha256"] == p.read(receipt)["input"] == hashes["input"]
    ids = data["image_ids"]
    assert len(ids) == 2048 and len(set(ids)) == 1982
    base = set(ids[:1536])
    assert sum(i in base for i in ids) == hashes["fit"]
    assert not set(ids).intersection(r["id"] for r in p.read(LABELS)["images"])
    excluded = set(p.read(prior)["image_ids"])
    fit, check = [], []
    visited = set()
    for i, image in enumerate(ids):
        if image not in visited and image not in excluded:
            (fit if image in base else check).append(i)
            visited.add(image)
    fit, check = fit[:FIT], check[:CHECK]
    assert len(fit) == FIT and len(check) == CHECK
    assert len({ids[i] for i in fit + check}) == FIT + CHECK
    return {
        "fit": fit,
        "check": check,
        "cache": hashes["cache"],
        "manifest": hashes["manifest"],
        "exclude": p.sha(prior),
        "source": p.sha(index),
        "dataset": "COCO train2017",
        "seed": 1221,
    }


def design():
    return dict(
        **evidence("uniform", __file__),
        variant=p.sha(Path(v.__file__)),
        samples=split(),
        teacher="input8",
        rank_bits=list(RANK_BITS),
        confirm_bits=list(TEST_BITS),
        max_share=CAP,
        max_sites=LIMIT,
        scale_only=list(v.PRE_NORM),
        objective="per crop mean of 1-exp(-squared_pixel_error/128), weighted by A8 joint confidence squared",
        within="Average relative loss across bit widths, equal weights, lowest number of exceptions within one paired standard error of best",
        threshold="Use a rescue only for >=1% mean relative improvement and >1.96 paired standard errors over using no rescue",
        validation_ap=False,
        weights=p.QMS["m04"],
    )


def batch(net, policy, x):
    import torch
    from adaptive.graph_replay import Replay
    from infer import IntegersOnly

    assert len(x) % BATCH == 0
    graph = Replay(net, x[:BATCH], audit=IntegersOnly)
    policy.reset()
    net.counts.zero_()
    pieces = [graph(chunk) for chunk in x.split(BATCH)]
    items = {k: torch.cat([a[k] for a in pieces]).cpu().numpy() for k in pieces[0]}
    assert sum(n for _, n in net.counts.tolist()) == 847872 * len(x)
    return items, policy.report()


def error(ref, out):
    delta = (out["xy"].astype(np.float64) - ref["xy"]) / 128
    sq = (delta**2).sum(2)
    weight = (np.maximum(ref["score"].astype(np.float64), 1) / 32768) ** 2
    weight = weight / weight.sum(1, keepdims=True)
    loss = ((1 - np.exp(-sq / 128)) * weight).sum(1)
    assert np.isfinite(loss).all() and loss.min() >= 0
    return loss, {
        "loss": float(loss.mean()),
        "pixels": float((np.sqrt(sq) * weight).sum(1).mean()),
        "cell_change_pct": float(100 * (ref["selected"] != out["selected"]).mean()),
    }


def path(b, i):
    return v.CAL / "sites" / f"a{b}-{i:03}.json"


def standard_error(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def selection(net, policy, pixels, teacher):
    sites = v.inventory()
    ids = [v.sid(row) for row in sites]
    sizes = {v.sid(row): row["values"] for row in sites}
    total = sum(sizes.values())
    size = FIT + CHECK
    train = slice(None, FIT)
    held = slice(FIT, size)
    version = p.sha(DESIGN)

    def run(b, wide, promote=(), indices=train):
        v.configure(policy, b, wide, promote)
        out, report = batch(net, policy, pixels[indices])
        actual = v.check(report, b, wide, promote)
        assert all(
            r["values"] == len(pixels[indices]) * sizes[k] for k, r in actual.items()
        )
        ref = {k: z[indices] for k, z in teacher.items()}
        losses, row = error(ref, out)
        row.update(
            clipped=sum(r["clipped"] for r in actual.values()),
            downsample_clips=[actual["feature/" + s]["clipped"] for s in v.PRE_NORM],
        )
        return losses, row

    # Choose whether the step-only control is justified on training images.
    steps = []
    for b in p.BITS:
        base, a = run(b, False)
        large, c = run(b, True)
        improvement = (base - large) / base.mean()
        steps.append(
            {
                "bits": b,
                "base": a,
                "extended": c,
                "gain": float(improvement.mean()),
                "se": standard_error(improvement),
            }
        )
        print(
            p.current(),
            "pre-norm scales A" + str(b),
            round(a["loss"], 6),
            round(c["loss"], 6),
            a["downsample_clips"],
            flush=True,
        )
    use_wide = (
        sum(s["gain"] for s in steps if s["bits"] in TEST_BITS) / len(TEST_BITS) > 0.01
    )
    control = {s["bits"]: s["extended" if use_wide else "base"] for s in steps}
    p.write(
        v.CAL / "scales.json",
        {"version": version, "use_wide": use_wide, "steps": steps},
    )

    # A fresh CUDA graph is captured for each precision map.
    results = {k: [] for k in ids}
    for b in RANK_BITS:
        for i, k in enumerate(ids):
            target = path(b, i)
            if not target.exists():
                _, row = run(b, use_wide, (k,))
                p.write(
                    target,
                    dict(
                        version=version,
                        site=k,
                        bits=b,
                        wide=use_wide,
                        **row,
                        gain=1 - row["loss"] / control[b]["loss"],
                    ),
                )
            r = p.read(target)
            assert (r["site"], r["version"], r["bits"], r["wide"]) == (
                k,
                version,
                b,
                use_wide,
            )
            results[k].append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(ids):
                print(
                    p.current(),
                    "single-site A" + str(b),
                    i + 1,
                    "/",
                    len(ids),
                    flush=True,
                )
                gc.collect()
    ranking = sorted(
        (
            {
                "site": k,
                "share": sizes[k] / total,
                "gain": sum(x["gain"] for x in t) / len(t),
                "runs": t,
            }
            for k, t in results.items()
        ),
        key=lambda r: (-r["gain"], r["site"]),
    )
    picks = []
    for r in ranking:
        k = r["site"]
        if (
            r["gain"] > 0
            and len(picks) < LIMIT
            and sum(sizes[s] for s in picks + [k]) <= CAP * total
        ):
            picks.append(k)
    p.write(
        v.CAL / "ranking.json",
        {"version": version, "ranks": ranking, "candidates": picks},
    )
    print(p.current(), "shortlist", picks, flush=True)

    # Hold out one unique image per crop for the final prefix comparison.
    checks = []
    curves = []
    for n in range(len(picks) + 1):
        selected = picks[:n]
        vals = []
        rows = []
        for b in TEST_BITS:
            loss, row = run(b, use_wide, selected, held)
            vals.append(loss)
            rows.append(dict(bits=b, **row))
        losses = np.stack(vals)
        if n == 0:
            base_losses = losses
        paired = ((base_losses - losses) / base_losses.mean(1, keepdims=True)).mean(0)
        curves.append(paired)
        checks.append(
            {
                "sites": selected,
                "n": n,
                "share": sum(sizes[s] for s in selected) / total,
                "gain": float(paired.mean()),
                "se": standard_error(paired),
                "results": rows,
            }
        )
        print(p.current(), "held-out", n, round(checks[-1]["gain"], 6), flush=True)
    best = max(range(len(checks)), key=lambda i: checks[i]["gain"])
    chosen = best
    for i in range(best + 1):
        diff = curves[best] - curves[i]
        if diff.mean() <= standard_error(diff):
            chosen = i
            break
    if checks[chosen]["gain"] < max(0.01, 1.96 * checks[chosen]["se"]):
        chosen = 0
    p.write(
        v.DECISION,
        {
            "version": version,
            "scales": p.sha(v.CAL / "scales.json"),
            "ranked": p.sha(v.CAL / "ranking.json"),
            "widen": use_wide,
            "chosen": chosen,
            "sites": picks[:chosen],
            "share": checks[chosen]["share"],
            "checks": checks,
        },
    )
    print(p.current(), "selected", chosen, picks[:chosen], flush=True)


def main():
    import act_ops
    import torch

    use = design()
    assert use == p.read(DESIGN)
    with torch.inference_mode():
        with np.load(RGB) as z:
            x = z["pixels"][use["samples"]["fit"] + use["samples"]["check"]]
        assert x.dtype == np.uint8 and x.shape == (FIT + CHECK, 3, 256, 192)
        pixels = torch.from_numpy(x).cuda()
        ref, reference = act_ops.install(p.load("m04"), "m04", "input8")
        teacher, _ = batch(ref, reference, pixels)
        del ref, reference
        net, policy = v.install(p.load("m04"), 5)
        for b, promote in ((5, ()), (8, tuple(map(v.sid, v.inventory())))):
            expected, stats = act_ops.install(p.load("m04"), "m04", "uniform" + str(b))
            x, sites = batch(expected, stats, pixels[:BATCH])
            v.configure(policy, 5, False, promote)
            y, records = batch(net, policy, pixels[:BATCH])
            v.check(records, 5, False, promote)
            for k, a in x.items():
                np.testing.assert_array_equal(y[k], a)
            assert sites == records
            print(p.current(), "complete map matches A" + str(b), flush=True)
        selection(net, policy, pixels, teacher)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        p.write(DESIGN, design())
    p.queue(
        __file__,
        "sensitivity",
        [path(b, i) for b in RANK_BITS for i in range(len(v.inventory()))]
        + [v.DECISION],
        main,
    )
