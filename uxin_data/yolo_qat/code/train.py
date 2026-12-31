"""Person-weighted joint LSQ, restricted to the 42 selected H5 neck matrices.

Use the original S16 integer forward and surrogate derivatives from study27.joint.
Change the signed range, LSQ factor, latent clamp and packer to the H5 lattice.
"""

import gc
import math
import sys
import time
from itertools import chain
from pathlib import Path
from unittest.mock import patch

import numpy as np
from config import (
    ARM,
    BACKBONES,
    EPOCHS,
    FITS,
    PROTOCOL,
    RATES,
    SEEDS,
    SPLITS,
    WIDTH,
    WORK,
    cache,
    fit_path,
    key,
    locked,
    model,
    read,
    sha,
    tag,
    weights,
    write,
)
from run import run, worker

LO = -(1 << (WIDTH - 1))
HI = -LO - 1


def recipe(b, s):
    return dict(
        arm=ARM,
        seed=s,
        parent=key(b),
        teacher=key(b, teacher=True),
        script=sha(Path(__file__)),
        protocol=sha(PROTOCOL),
        cache=sha(cache(b) / "index.json"),
        lr_weight=RATES[0],
        lr_scale=RATES[1],
        epochs=EPOCHS,
        bits=WIDTH,
        range=[LO, HI],
        latent=[LO - 2, HI + 2],
        mask=[0.5, 0.5],
        clip=10.0,
    )


def export(p):
    import torch
    from adaptive.grids import encode
    from bitstorage import decode_groups

    with torch.no_grad():
        p.weights()
        data = encode(p.op.q, p.op.mul, p.shift, p.op.q.reshape(p.shape), WIDTH)
        restored = decode_groups(data, math.prod(p.shape))
        assert np.array_equal(restored["grid"], p.op.q.cpu().numpy())
        assert np.array_equal(restored["mult"], p.op.mul.cpu().numpy())
        return data


def read_features(b):
    from study27 import joint

    root = cache(b)
    stamp = read(root / "complete.json")
    assert stamp["images"] == sha(WORK / "images.json") and stamp["index"] == sha(
        root / "index.json"
    )
    idx = read(root / "index.json")
    source = idx["samples"]
    assert {
        k: sum(row["count"] for row in rows) for k, rows in source.items()
    } == SPLITS
    assert len(source["train"]) == 101
    with patch.object(joint, "CACHE", root):
        sets = [[joint.features(r) for r in source[k]] for k in ("train", "check")]
    return idx, *sets


def train_one(bank, b, s, idx, batches, checks):
    import torch
    from final06.system_pose import save
    from study27 import joint
    from study27.control import current

    name = tag(b, s)
    spec = recipe(b, s)
    print(current(), "train", name, key(b), "->", key(b, s), flush=True)
    torch.manual_seed(1227)
    base, digest = model(bank, key(b))
    assert digest == idx["parent"]
    g = joint.Graph(base, bank, ARM)
    assert all(
        math.isclose(p.factor, 1 / math.sqrt(p.width * HI)) for p in g.parts.values()
    )
    for data in (batches[0], checks[0]):
        joint.check_forward(g, base, data, True)
    groups = [
        dict(params=[getattr(p, attr) for p in g.parts.values()], lr=lr)
        for attr, lr in zip(("latent", "scale"), RATES, strict=True)
    ]
    opt = torch.optim.Adam(groups, eps=1e-12, foreach=False)
    params = list(chain.from_iterable(x["params"] for x in groups))
    rng = torch.Generator().manual_seed(s)
    curves = [joint.evaluate(g, checks)]
    log = []
    steps = 0
    t0 = time.monotonic()
    print(current(), name, "before", curves[0].mean(0).tolist(), flush=True)
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for num in torch.randperm(len(batches), generator=rng).tolist():
            x, y, scores = joint.batch(batches[num])
            opt.zero_grad(set_to_none=True)
            out = joint.fusion(g, x)
            loss = joint.objective(out, y, scores).mean(0)[1]
            loss.backward()
            if steps == 0:
                assert all(
                    p.grad is not None and p.grad.count_nonzero().item() for p in params
                )
            torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for p in g.parts.values():
                    p.scale.clamp_(-joint.LIMIT, joint.LIMIT)
                    p.latent.clamp_(LO - 2, HI + 2)
            losses.append(loss.detach())
            steps += 1
        hold = joint.evaluate(g, checks)
        curves.append(hold)
        entry = dict(
            epoch=epoch,
            step=steps,
            train=float(torch.stack(losses).mean()),
            check=hold.mean(0).tolist(),
        )
        log.append(entry)
        print(
            current(),
            name,
            "epoch",
            epoch,
            "steps",
            steps,
            "train",
            round(entry["train"], 6),
            "check",
            entry["check"][:2],
            "seconds",
            round(time.monotonic() - t0, 1),
            flush=True,
        )
        write(WORK / "train-jobs/epoch.json", dict(run=name, **entry), mutable=True)
    assert steps == 404
    for data in (batches[0], checks[0]):
        joint.check_forward(g, base, data)
    parent = bank.components(key(b))
    fields = {k: v for k, v in parent.items() if bank.owners.get(k) == "neck"}
    for p in g.parts.values():
        fields[p.key] = export(p)
    changed = joint.difference(g)
    count = sum(v["codes"] for v in changed.values())
    mult = sum(v["multipliers"] for v in changed.values())
    assert 0 < count < 7416064 and 0 < mult <= 110336 and len(changed) == 42
    record = dict(
        changed_codes=count,
        changed_multipliers=mult,
        per_layer=changed,
        steps=steps,
        holdout=np.stack(curves).mean(1).tolist(),
        history=log,
        max_abs_q11=int(g.check_magnitude),
    )
    assert record["max_abs_q11"] < 2**24
    if not (bank.store / name).exists():
        bank.save(name, WIDTH, fields, spec, record, regions=["neck"])
    assert bank.info(name)["recipe"] == spec and bank.info(name)["codebook"] == {
        "neck": 5
    }
    active = {v.key for v in g.parts.values()}
    result = bank.components(key(b, s))
    assert result.keys() == parent.keys()
    for k, v in result.items():
        expected = fields[k] if k in active else parent[k]
        assert v.keys() == expected.keys() and all(
            a.dtype == expected[n].dtype and np.array_equal(a, expected[n])
            for n, a in v.items()
        )
    replay, h = model(bank, key(b, s))
    assert h != digest
    for data in (batches[0], checks[0]):
        joint.check_forward(g, replay, data)
    checks_out = fit_path(name).with_suffix(".npz")
    save(checks_out, {"checks": np.stack(curves)})
    write(
        fit_path(name),
        dict(
            run=name,
            key=key(b, s),
            recipe=spec,
            bank=bank.info(name)["sha256"],
            replay=h,
            checks=sha(checks_out),
            metrics=record,
        ),
    )
    print(
        current(),
        name,
        "verified integer export",
        count,
        "codes",
        mult,
        "steps changed",
        flush=True,
    )


def train():
    import torch
    from study27 import baseball, joint

    assert locked() == read(WORK / "images.json")["design"]
    assert (joint.RATE_W, joint.RATE_S) == RATES and joint.EPOCHS == EPOCHS
    with baseball.locations(), patch.multiple(joint, WMIN=LO, WMAX=HI):
        for b in BACKBONES:
            bank = weights()
            features = None
            for s in SEEDS:
                name = tag(b, s)
                if not fit_path(name).exists():
                    if features is None:
                        features = read_features(b)
                    train_one(bank, b, s, *features)
                rec = read(fit_path(name))
                assert (
                    rec["recipe"] == recipe(b, s)
                    and rec["bank"] == bank.info(name)["sha256"]
                )
                assert rec["checks"] == sha(fit_path(name).with_suffix(".npz"))
                gc.collect()
                torch.cuda.empty_cache()
            del bank, features


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["worker"]:
        worker(train)
    elif not sys.argv[1:]:
        locked()
        run(WORK / "train-jobs", [fit_path(t) for t in FITS], __file__)
    else:
        raise SystemExit("Run without arguments")
