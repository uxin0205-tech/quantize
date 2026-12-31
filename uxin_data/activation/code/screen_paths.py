"""Check whether connected residual outputs need joint protection.

A new train-only seed measures coherent sets, retaining the same QMS and three
extended pre-norm steps. Whole-region interventions are diagnostics only.
"""

import gc
import sys

import act_plan as p
import local_groups as g
import numpy as np
import screen_pose as sp
import variants as v
from final06.system_eval import LABELS
from sweep_det import evidence

ROOT = p.WORK / "paths"
DESIGN = ROOT / "design.json"
CHOICE = ROOT / "selection.json"
RGB = sp.ROOT / "seed-1223.npz"
FIT = 1024
HOLD = 384


def spec():
    inv = v.inventory()
    full = {
        k: tuple(v.sid(r) for r in inv if r["region"] == k) for k in p.levels("m04")
    }
    t = full["transformer"]

    def features(keys):
        return tuple("feature/" + k for k in keys)

    early = features(g.stream(2))
    trail = features(g.stream(4))
    protected = tuple(p.read(v.DECISION)["sites"])
    skip = tuple(k for k in trail if k.endswith(".skip") or ".layers." not in k)
    att = tuple(k for k in trail if k.endswith("fn.to_out.0"))
    hidden = tuple(k for k in t if k.endswith(".net.0"))
    proj = tuple(k for k in t if k.endswith(".to_qkv"))
    selected = {
        "protected": protected,
        "focus": features(g.PICKS),
        "skip": skip,
        "skip_attention": skip + att,
        "first": early,
        "residual": trail,
        "first_mlp": early + hidden[:2],
        "first_qkv": early + proj[:2],
        "first_both": early + hidden[:2] + proj[:2],
        "skip_both": skip + hidden + proj,
        "first_all_skip": tuple(dict.fromkeys(early + skip)),
        "skip_mlp": skip + hidden,
        "first_all_attention": tuple(dict.fromkeys(early + skip + att)),
    }
    diagnostic = {f"region_{k}": v for k, v in full.items()}
    counts = {v.sid(r): r["values"] for r in inv}
    result = {}
    for name, sites in {"scaled": (), "grouped": (), **selected, **diagnostic}.items():
        share = sum(counts[k] for k in sites) / sum(counts.values())
        if name in selected:
            assert (
                len(set(sites)) == len(sites) <= 18
                and share <= 0.05
                and set(sites) <= set(t)
            )
        result[name] = {
            "sites": list(sites),
            "share": share,
            "eligible": name in selected,
        }
    return result


def samples():
    info = p.ENGINE / "runs/final06/study27/pose/protocol.json"
    stamps = p.read(info)["inputs"]["1223"]
    f = sp.ROOT / "fit_1223_2048_plain.json"
    ids = p.read(f)["image_ids"]
    assert (
        len(ids) == 2048
        and p.sha(f) == stamps["manifest"]
        and p.sha(RGB) == stamps["cache"]
    )
    assert p.sha(sp.ROOT / "seed-1223.json") == stamps["receipt"]
    assert p.read(f)["input_sha256"] == stamps["input"]
    assert set(ids).isdisjoint(r["id"] for r in p.read(LABELS)["images"])
    excluded = set(
        p.read(p.ENGINE / "runs/m04/adaptive/fit_1220_384_plain.json")["image_ids"]
    )
    for old in (1221, 1222):
        excluded.update(p.read(sp.ROOT / f"fit_{old}_2048_plain.json")["image_ids"])
    main = set(ids[:1536])
    assert sum(i in main for i in ids) == stamps["fit"]
    fit, check = [], []
    for i, key in enumerate(ids):
        if key not in excluded:
            (fit if key in main else check).append(i)
            excluded.add(key)
    assert len(fit) >= FIT and len(check) >= HOLD
    return {
        "fit": fit[:FIT],
        "check": check[:HOLD],
        "seed": 1223,
        "dataset": "COCO train2017",
        "manifest": stamps["manifest"],
        "cache": stamps["cache"],
    }


def design():
    return dict(
        samples=samples(),
        teacher="input8",
        scale_plan=p.sha(v.DECISION),
        group_plan=p.sha(g.CHOICE),
        constrained=spec(),
        weights=p.QMS["m04"],
        objective="minimum average relative A7-A4 loss, prefer lower A8 share within one paired standard error",
        gate="Require >3% loss reduction and >1.96 SE over both grouped and protected on new crops",
        **evidence("uniform", __file__),
    )


def path(name):
    return ROOT / "fit" / (name + ".json")


def run_case(name, case, net, stats, x, ref):
    loss = []
    rows = []
    for b in sp.TEST_BITS:
        if name == "grouped":
            config = p.read(g.CHOICE)["config"]
            other, policy = g.install(p.load("m04"), b, config)
            out, measure = sp.batch(other, policy, x)
            g.validate(measure, b, config)
            del other, policy
        else:
            v.configure(stats, b, True, case["sites"])
            out, measure = sp.batch(net, stats, x)
            v.check(measure, b, True, case["sites"])
        values, row = sp.error(ref, out)
        rows.append(dict(bits=b, **row))
        loss.append(values)
    gc.collect()
    return np.stack(loss), rows


def gains(control, loss):
    return ((control - loss) / control.mean(1, keepdims=True)).mean(0)


def main():
    import act_ops
    import torch

    job = design()
    assert p.read(DESIGN) == job
    version = p.sha(DESIGN)
    with torch.inference_mode():
        s = job["samples"]
        with np.load(RGB) as store:
            x = torch.from_numpy(store["pixels"][s["fit"] + s["check"]]).cuda()
        teacher, observer = act_ops.install(p.load("m04"), "m04", "input8")
        ref, _ = sp.batch(teacher, observer, x)
        del teacher, observer
        train = {k: a[:FIT] for k, a in ref.items()}
        check = {k: a[FIT:] for k, a in ref.items()}
        net, stats = v.install(p.load("m04"), 5, True)
        candidates = spec()
        effects = {}
        for name, case in candidates.items():
            f = path(name)
            if not f.exists():
                losses, rows = run_case(name, case, net, stats, x[:FIT], train)
                if name == "scaled":
                    baseline = losses
                delta = gains(baseline, losses)
                info = {
                    "design": version,
                    "name": name,
                    "config": case,
                    "scores": rows,
                    "gain": float(delta.mean()),
                    "se": sp.standard_error(delta),
                    "curve": delta.tolist(),
                }
                if name == "scaled":
                    info["baseline"] = losses.tolist()
                p.write(f, info)
                print(
                    p.current(),
                    name,
                    round(info["gain"], 4),
                    *[round(r["loss"], 4) for r in rows],
                    flush=True,
                )
            info = p.read(f)
            assert info["design"] == version and info["config"] == case
            if name == "scaled":
                baseline = np.array(info["baseline"])
            if case["eligible"]:
                effects[name] = np.array(info["curve"])
        best = max(effects, key=lambda k: effects[k].mean())
        ties = [
            n
            for n, item in effects.items()
            if (effects[best] - item).mean() <= sp.standard_error(effects[best] - item)
        ]
        picked = min(ties, key=lambda n: (candidates[n]["share"], -effects[n].mean()))
        holdout = {}
        scores = {}
        for name in dict.fromkeys(("protected", "grouped", picked)):
            holdout[name], scores[name] = run_case(
                name, candidates[name], net, stats, x[FIT:], check
            )
        compare = {}
        selected = True
        for ctrl in ("protected", "grouped"):
            d = gains(holdout[ctrl], holdout[picked])
            compare[ctrl] = {"gain": float(d.mean()), "se": sp.standard_error(d)}
            selected = selected and bool(
                d.mean() > max(0.03, 1.96 * sp.standard_error(d))
            )
        p.write(
            CHOICE,
            {
                "design": version,
                "sources": {k: p.sha(path(k)) for k in candidates},
                "best": best,
                "tied": ties,
                "proposed": picked,
                "selected": selected,
                "candidate": candidates[picked],
                "holdout": scores,
                "comparison": compare,
            },
        )
        print(p.current(), "new branch", selected, picked, compare, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        p.write(DESIGN, design())
    p.queue(__file__, "paths", [path(k) for k in spec()] + [CHOICE], main)
