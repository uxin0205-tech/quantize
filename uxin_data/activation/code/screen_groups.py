"""Select small groups or wide steps, keeping every activation at the requested width.

Use the seed 1222 COCO train2017 cache after excluding every image used during
the first screen. Freeze one map for all bit widths before the 5k evaluation.
"""

import gc
import sys
from pathlib import Path

import act_plan as p
import local_groups as groups
import numpy as np
import screen_pose as sp
import variants as v
from final06.system_eval import LABELS
from sweep_det import evidence

DESIGN = groups.ROOT / "design.json"
RGB = sp.ROOT / "seed-1222.npz"


def samples():
    f = sp.ROOT / "fit_1222_2048_plain.json"
    info = p.ENGINE / "runs/final06/study27/pose/protocol.json"
    stamps = p.read(info)["inputs"]["1222"]
    meta = p.read(f)
    assert p.sha(f) == stamps["manifest"] and p.sha(RGB) == stamps["cache"]
    src = sp.ROOT / "seed-1222.json"
    assert p.sha(src) == stamps["receipt"]
    assert meta["input_sha256"] == stamps["input"] == p.read(src)["input"]
    ids = meta["image_ids"]
    assert len(ids) == 2048 and not set(ids).intersection(
        r["id"] for r in p.read(LABELS)["images"]
    )
    split = set(ids[:1536])
    assert sum(x in split for x in ids) == stamps["fit"]
    exclude = set(p.read(sp.ROOT / "fit_1221_2048_plain.json")["image_ids"])
    exclude.update(
        p.read(p.ENGINE / "runs/m04/adaptive/fit_1220_384_plain.json")["image_ids"]
    )
    fit, check = [], []
    for i, x in enumerate(ids):
        if x in exclude:
            continue
        (fit if x in split else check).append(i)
        exclude.add(x)
    assert len(fit) >= sp.FIT and len(check) >= sp.CHECK
    return {
        "seed": 1222,
        "fit": fit[: sp.FIT],
        "check": check[: sp.CHECK],
        "manifest": stamps["manifest"],
        "cache": stamps["cache"],
        "dataset": "COCO train2017",
        "overlap_first_screen": 0,
        "overlap_val2017": 0,
    }


def design():
    candidates = groups.specifications()
    for config in candidates.values():
        budget = groups.costs(config)
        assert budget["total_share"] <= 0.05 and budget["extra_bpv_at_8"] <= 0.23
    return dict(
        teacher="input8",
        source_activations="scaled",
        weights=p.QMS["m04"],
        samples=samples(),
        objective="mean relative loss vs scaled over A7 to A4, use cheapest map within one paired SE of best",
        confirm="held out loss gain >=1% and greater than 1.96 paired SE, otherwise retain scaled",
        reference_design=p.sha(sp.DESIGN),
        implementation=p.sha(Path(groups.__file__)),
        candidates=candidates,
        **evidence("uniform", __file__),
    )


def path(name):
    return groups.ROOT / "fit" / (name + ".json")


def measure(name, b, x, ref):
    config = groups.specifications()[name]
    net, policy = groups.install(p.load("m04"), b, config)
    out, report = sp.batch(net, policy, x)
    actual = groups.validate(report, b, config)
    total = sum(r["values"] for r in actual.values())
    nominal = sum(r["values"] for r in v.inventory())
    budget = groups.costs(config)
    assert total == (nominal + budget["extra_input_values"]) * len(x)
    if name == "scaled":
        # Reference equivalence including every integer prediction.
        plain, stats = v.install(p.load("m04"), b, True)
        control, sites = sp.batch(plain, stats, x[: sp.BATCH])
        for k, a in out.items():
            np.testing.assert_array_equal(a[: sp.BATCH], control[k])
        assert {r["bits"] for r in sites} == {b}
        del plain, stats
    losses, row = sp.error(ref, out)
    row.update(
        bits=b,
        clipped=sum(r["clipped"] for r in actual.values()),
        scans=sum(n for n, _ in net.counts.tolist()),
    )
    del net, policy
    gc.collect()
    return losses, row


def fit(train, held, ref, refcheck):
    vote = {}
    version = p.sha(DESIGN)
    spec = groups.specifications()
    for name, c in spec.items():
        f = path(name)
        if not f.exists():
            curves = []
            details = []
            for b in sp.TEST_BITS:
                losses, row = measure(name, b, train, ref)
                curves.append(losses)
                details.append(row)
            losses = np.stack(curves)
            if name == "scaled":
                baseline = losses
            effect = ((baseline - losses) / baseline.mean(1, keepdims=True)).mean(0)
            item = {
                "design": version,
                "name": name,
                "config": c,
                "budget": groups.costs(c),
                "gain": float(effect.mean()),
                "se": sp.standard_error(effect),
                "scores": details,
                "curve": effect.tolist(),
            }
            if name == "scaled":
                item["baseline"] = baseline.tolist()
            p.write(f, item)
            print(
                p.current(),
                name,
                "fit",
                round(item["gain"], 4),
                "loss",
                *[round(d["loss"], 4) for d in details],
                flush=True,
            )
        item = p.read(f)
        assert (
            item["design"] == version and item["config"] == c and item["name"] == name
        )
        if name == "scaled":
            baseline = np.array(item["baseline"])
        vote[name] = np.array(item["curve"])
    best = max(vote, key=lambda k: vote[k].mean())
    allowed = []
    for name, curve in vote.items():
        diff = vote[best] - curve
        if diff.mean() <= sp.standard_error(diff):
            allowed.append(name)
    proposed = min(
        allowed,
        key=lambda k: (groups.costs(spec[k])["extra_bpv_at_8"], -vote[k].mean()),
    )
    check = {}
    for name in dict.fromkeys(("scaled", proposed)):
        losses = []
        rows = []
        for b in p.BITS:
            loss, row = measure(name, b, held, refcheck)
            losses.append(loss)
            rows.append(row)
        values = np.stack(losses)[1:]
        if name == "scaled":
            reference = values
        delta = ((reference - values) / reference.mean(1, keepdims=True)).mean(0)
        check[name] = {
            "gain": float(delta.mean()),
            "se": sp.standard_error(delta),
            "scores": rows,
        }
        print(p.current(), "check", name, round(delta.mean(), 4), flush=True)
    a = check[proposed]
    selected = proposed if a["gain"] > max(0.01, 1.96 * a["se"]) else "scaled"
    p.write(
        groups.CHOICE,
        {
            "design": version,
            "sources": {k: p.sha(path(k)) for k in spec},
            "best": best,
            "tied": allowed,
            "proposed": proposed,
            "selected": selected,
            "config": spec[selected],
            "cost": groups.costs(spec[selected]),
            "checks": check,
        },
    )
    print(p.current(), "selected", selected, flush=True)


def main():
    import act_ops
    import torch

    setup = design()
    assert p.read(DESIGN) == setup
    with torch.inference_mode():
        with np.load(RGB) as z:
            x = torch.from_numpy(
                z["pixels"][setup["samples"]["fit"] + setup["samples"]["check"]]
            ).cuda()
        net, stats = act_ops.install(p.load("m04"), "m04", "input8")
        teacher, _ = sp.batch(net, stats, x)
        del net, stats
        fit(
            x[: sp.FIT],
            x[sp.FIT :],
            {k: a[: sp.FIT] for k, a in teacher.items()},
            {k: a[sp.FIT :] for k, a in teacher.items()},
        )


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        p.write(DESIGN, design())
    p.queue(
        __file__,
        "grouping",
        [path(k) for k in groups.specifications()] + [groups.CHOICE],
        main,
    )
