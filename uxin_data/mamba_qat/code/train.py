"""Train from a single N5/N6/H5/N7 start. Never use COCO validation for training."""

import gc
import os
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import design as d
import numpy as np
import torch
from adaptive.m04_readout import load
from design import WORK, read, sha, write
from final06 import system_eval as se
from infer import network
from mixed import Student, teacher_targets
from study27.control import current
from study27.pose_fit import same, verify


@cache
def split_info():
    val = {row["id"] for row in read(se.LABELS)["images"]}
    cal = set(read(d.CAL)["image_ids"])
    assert len(val) == 5000 and len(cal) == 380 and not cal & val
    design = read(d.plan.ENGINE / "runs/final06/study27/pose/protocol.json")
    records = {}
    for seed in d.SEEDS:
        f = d.CACHE / f"seed-{seed}.json"
        path = d.CACHE / f"fit_{seed}_2048_plain.json"
        receipt = read(f)
        origin = design["inputs"][str(seed)]
        assert sha(f) == origin["receipt"] and sha(path) == origin["manifest"]
        assert sha(f.with_suffix(".npz")) == origin["cache"] == receipt["cache"]
        images = read(path)["image_ids"]
        assert len(images) == 2048 and not val.intersection(images)
        fitids = set(images[: 3 * len(images) // 4])
        records[seed] = (images, fitids, receipt)
    # A check image cannot appear in any student's fit or in N5/N6/H5/N7 calibration.
    exclude = cal.union(*(ids for _, ids, _ in records.values()))
    splits = {}
    for seed, (images, fitids, rec) in records.items():
        tr = [i for i, img in enumerate(images) if img in fitids]
        dev = [i for i, img in enumerate(images) if img not in exclude]
        assert len(tr) == rec["fit"] and len(dev) > 350
        splits[seed] = (tr, dev, rec)
    return splits


def protocol():
    meta = {}
    for s, (tr, dev, r) in split_info().items():
        meta[str(s)] = {
            "input": r["cache"],
            "fit": len(tr),
            "check": len(dev),
            "removed_from_check": r["check"] - len(dev),
            "teacher": r["teacher"],
        }
    shared = [
        "study27/pose_grid.py",
        "study27/pose_fit.py",
        "adaptive/m04_qat.py",
        "adaptive/m04_block.py",
        "adaptive/m04_local.py",
        "adaptive/m04_scan_fit.py",
        "adaptive/m04_adjoint.py",
        "adaptive/grids.py",
        "adaptive/storage.py",
        "region_fit.py",
        "integer_ops.py",
        "m04_integer.py",
    ]
    return {
        "source": d.model_record("ptq"),
        "seed_data": meta,
        "scopes": d.SCOPES,
        "arms": d.ARMS,
        "batch": d.BATCH,
        "epochs": d.EPOCHS,
        "steps": 392,
        "pilot": d.PILOT,
        "rate_pairs": [list(v) for v in d.RATES],
        "pilot_seed": d.SEEDS[0],
        "teacher": "w8_w8_w8_w8",
        "order": "per-seed permutation",
        "choose": "minimum holdout objective after 48 updates",
        "checkpoint": "last",
        "objective": "W8 q,v vector NMSE. For readout, detached local W8 probability, direct, offset and logit NMSE.",
        "ratio": [0.75, 1.25],
        "optimizer": "Adam",
        "clip_norm": 1.0,
        "codes": {k: sha(d.CODE / k) for k in ("design.py", "mixed.py", "train.py")},
        "engine": {k: sha(d.plan.ENGINE / k) for k in shared},
        "detectors": list(d.DETECTORS),
        "comparisons": "7 x 55, paired by 5000 image IDs, 10000 draws, seed 1213",
        "main": "18 arms vs PTQ with YOLO C6 PTQ. Other combinations are exploratory.",
    }


def data(bank, seed, readout):
    tr, dev, _ = split_info()[seed]
    with np.load(d.CACHE / f"seed-{seed}.npz") as f:
        x, q, v, prob, score = [
            torch.from_numpy(f[k]).cuda() for k in ("pixels", "q", "v", "prob", "score")
        ]
    assert x.dtype == torch.uint8 and x.shape == (2048, 3, 256, 192)
    target = (q, v, prob, score)
    if readout:
        target += teacher_targets(load(bank, "w8_w8_w8_w8"), bank, x, target)
    return x, target, torch.tensor(tr, device="cuda"), torch.tensor(dev, device="cuda")


@torch.no_grad()
def validate(model, x, target, dev):
    values = []
    for idx in dev.split(d.BATCH):
        values.append(torch.stack(model.objective(x, target, idx)) * len(idx))
    result = (torch.stack(values).sum(0) / len(dev)).tolist()
    assert all(np.isfinite(result)) and min(result) >= 0
    model.safety()
    return dict(
        zip(("objective", "vector_nmse", "cell_change_fraction"), result, strict=True)
    )


def rates(arm, idx):
    w, s = d.RATES[idx]
    return (0.0 if arm == "f" else w, 0.0 if arm == "w" else s)


@torch.no_grad()
def export(bank, model, name, probe, recipe):
    expected = verify(model, probe)
    detail = {}
    scope, arm, _ = d.TRAIN[name]
    bankdir = WORK / "bank"
    bankdir.mkdir(exist_ok=True)
    for letter, zone, method in zip(
        d.CODES, d.ZONES, d.key(name).split("_"), strict=True
    ):
        if letter not in scope:
            assert method == d.POLICY[zone]
            continue
        packed = {k: v for k, v in model.fields.items() if bank.owners.get(k) == zone}
        stats = {}
        for k, m in model.active.items():
            if m.zone != zone:
                continue
            row = m.packed()
            old = packed[k]
            assert row.keys() == old.keys()
            for label in row:
                if label not in ("stream", "mult"):
                    np.testing.assert_array_equal(row[label], old[label])
            packed[k] = row
            stats[m.name] = m.metric()
        sums = {
            v: sum(m[v] for m in stats.values())
            for v in (
                "groups",
                "count",
                "changed_codes",
                "changed_multipliers",
                "changed_values",
                "saturated_offset",
            )
        }
        assert sums["count"] == bank.counts[zone]
        if arm == "f":
            assert sums["changed_codes"] == 0
        if arm == "w":
            assert sums["changed_multipliers"] == 0
        detail[zone] = dict(matrices=len(stats), **sums)
        if not (bankdir / method).exists():
            bank.store = bankdir
            bank.save(method, d.BITS[zone], packed, recipe, stats, [zone])
        assert bank.info(method)["recipe"] == recipe
        stored = bank.data(method)
        assert stored.keys() == packed.keys()
        for k, row in packed.items():
            for label, value in row.items():
                np.testing.assert_array_equal(stored[k][label], value)
    path = d.model_path(name)
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        dest = Path(temporary) / "model"
        desc = bank.export(d.key(name), dest)
        bank.verify_file(d.key(name), dest)
        assert desc["payload_sha256"] == sha(dest / "weights.bin")
        if path.exists():
            assert all(sha(file) == sha(path / file.name) for file in dest.iterdir())
        else:
            dest.rename(path)
    _, deployed = network(path)
    same(expected, deployed(probe))
    from types import MethodType

    from direct16 import bind
    from final06.pose_reader import read as joint4

    bind(deployed, d.plan.ROM, "m04")
    deployed.read = MethodType(joint4, deployed)
    same(expected, deployed(probe))
    assert int(deployed.counts[:, 0].sum()) == 0
    return desc, detail


def fit(bank, data, name, rate_id, mode):
    scope, arm, seed = d.TRAIN[name]
    x, target, tr, dev = data
    if mode == "probe":
        tr, dev = tr[:96], dev[:32]
    probe = x[torch.cat((tr[:4], dev[:4]))]
    torch.manual_seed(seed)
    net = network(d.MODEL)[1]
    with torch.no_grad():
        reference = net(probe)
    model = Student(bank, net, scope, arm)
    same(reference, verify(model, probe))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    lr = rates(arm, rate_id)
    groups = [
        (p, r) for p, r in zip((model.params_w, model.params_s), lr, strict=True) if p
    ]
    assert all(r > 0 for _, r in groups)
    opt = torch.optim.Adam(
        [{"params": p, "lr": r} for p, r in groups], eps=1e-10, foreach=False
    )
    history = [validate(model, x, target, dev)]
    steps = 0
    start = monotonic()
    print(current(), mode, name, lr, history[0], flush=True)
    for epoch in range(d.EPOCHS if mode == "train" else 1):
        order = tr[torch.randperm(len(tr), device="cuda", generator=gen)]
        if mode == "pilot":
            order = order[: d.PILOT * d.BATCH]
        for group, (_, v) in zip(opt.param_groups, groups, strict=True):
            group["lr"] = v * (1 - 0.85 * epoch / d.EPOCHS)
        for idx in order.split(d.BATCH):
            opt.zero_grad(set_to_none=True)
            objective, _, _ = model.objective(x, target, idx, check=steps == 0)
            objective.backward()
            if steps == 0:
                assert all(t.grad is not None for t in model.params)
                for group in (model.params_w, model.params_s):
                    if group:
                        assert all(
                            torch.stack(
                                [t.grad.count_nonzero() > 0 for t in group]
                            ).tolist()
                        ), "Disconnected matrix"
            torch.nn.utils.clip_grad_norm_(
                model.params, 1.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
            model.clamp_steps()
            steps += 1
        history.append(validate(model, x, target, dev))
        print(
            current(),
            name,
            steps,
            history[-1],
            round(monotonic() - start, 1),
            "s",
            flush=True,
        )
    assert steps == {"probe": 3, "pilot": d.PILOT, "train": 392}[mode]
    recipe = {
        "name": name,
        "scope": scope,
        "arm": arm,
        "seed": seed,
        "rates": list(lr),
        "steps": steps,
        "fit": len(tr),
        "check": len(dev),
        "source": d.KEY,
        "input": split_info()[seed][2]["cache"],
    }
    info = {"recipe": recipe, "history": history, "scans": model.safety()}
    if mode == "train":
        recipe["protocol"] = sha(WORK / "protocol.json")
        info["model"], info["changes"] = export(bank, model, name, probe, recipe)
    else:
        verify(model, probe)
        for m in model.active.values():
            m.packed()
    return info


def trial_paths(scope, arm):
    return [WORK / "pilots" / f"{scope}{arm}{i}.json" for i in range(len(d.RATES))]


def train(group):
    bank = d.bank()
    if group == "probe":
        samples = data(bank, 1221, True)
        checks = {}
        for name in (
            "tf1221",
            "tw1221",
            "tj1221",
            "bstrj1221",
            "rf1221",
            "sj1221",
            "bf1221",
        ):
            checks[name] = fit(bank, samples, name, 1, "probe")
            gc.collect()
        write(WORK / "probe.json", checks, mutable=True)
        return
    write(WORK / "protocol.json", protocol())
    for scope in dict.fromkeys(d.TRAIN[n][0] for n in d.cases(group)):
        for seed in d.SEEDS:
            todo = [
                name
                for name in d.cases(group)
                if d.TRAIN[name][0] == scope
                and d.TRAIN[name][2] == seed
                and not (WORK / "fits" / (name + ".json")).exists()
            ]
            if not todo:
                continue
            samples = data(bank, seed, "r" in scope)
            for name in todo:
                arm = d.TRAIN[name][1]
                trials = []
                for i, path in enumerate(trial_paths(scope, arm)):
                    if not path.exists():
                        assert seed == d.SEEDS[0]
                        result = fit(bank, samples, name, i, "pilot")
                        write(path, result)
                        gc.collect()
                    trial = read(path)
                    assert trial["recipe"]["rates"] == list(rates(arm, i))
                    assert trial["recipe"]["seed"] == d.SEEDS[0]
                    trials.append(trial)
                assert len({x["history"][0]["objective"] for x in trials}) == 1
                chosen = min(
                    range(len(trials)),
                    key=lambda i: trials[i]["history"][-1]["objective"],
                )
                result = fit(bank, samples, name, chosen, "train")
                if seed == d.SEEDS[0]:
                    assert trials[chosen]["history"][0] == result["history"][0]
                write(WORK / "fits" / (name + ".json"), result)
                for tag in d.key(name).split("_"):
                    if tag.startswith("q"):
                        bank.cache.pop(tag, None)
                gc.collect()
            del samples
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        os.environ["QAT_GROUP"] = sys.argv.pop(1)
    group = os.environ["QAT_GROUP"]
    if group == "probe":
        targets = [WORK / "probe.json"]
    else:
        targets = [WORK / "fits" / (n + ".json") for n in d.cases(group)]
    d.queue(__file__, WORK / f"train-{group}", targets, lambda: train(group))
