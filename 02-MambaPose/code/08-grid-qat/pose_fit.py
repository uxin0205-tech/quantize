"""Fit M04 upper layers only, store integer checkpoints, and score the original pipeline."""

import argparse
import math
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from adaptive.m04_local import indices, loss
from adaptive.m04_readout import load
from final06.method_sweep import bank_for
from final06.protocol import BASE, RUN, read, sha, write
from final06.system_eval import HERE

from .plan import SEEDS
from .pose_grid import Model
from .pose_plan import (
    ARMS,
    BATCH,
    EPOCHS,
    PILOTS,
    POSE,
    START,
    ZONES,
    components,
    data,
    key,
    name,
    policy,
)


def bank_at():
    bank = bank_for("m04", [*START.values(), BASE])
    bank.root = POSE
    bank.store = bank.root / "bank"
    bank.store.mkdir(exist_ok=True, parents=True)
    return bank


def parents(bank):
    u = read(HERE / "methods/models.json")["lsq4"]
    d = read(RUN / "followup/models/mstart/model.json")
    out = {}
    for family, tag, model, expected in (
        ("u", "lsq4", u, u["raw"]),
        ("d", "mstart", d, d["raw"]["payload_sha256"]),
    ):
        ref = read(HERE / "scores" / ("compact-" + tag) / "proof.json")
        with TemporaryDirectory(dir=POSE) as directory:
            payload = bank.export(START[family], Path(directory) / "check")
        if (
            payload["payload_sha256"] != expected
            or model["key"] != START[family]
            or ref["qms"] != model["qms"]
            or ref["inputs"] != sha(HERE / "crops/compact/proof.json")
            or ref["with_fp_opcode"]
        ):
            raise ValueError(("M04 initial weights differ", family))
        out[family] = {"qms": ref["qms"], "raw": expected}
    return out


def training(seed):
    file, info, p = data(seed)
    with np.load(file, allow_pickle=False) as f:
        x, *target = [
            torch.from_numpy(f[k]).cuda() for k in ("pixels", "q", "v", "prob", "score")
        ]
    tr, dev = indices(info)
    if (
        (len(tr), len(dev)) != (p["fit"], p["check"])
        or x.dtype != torch.uint8
        or x.shape != (2048, 3, 256, 192)
        or any(len(v) != len(x) for v in target)
    ):
        raise ValueError("Inconsistent input population")
    return x, target, tr, dev, p["cache"]


def same(a, b):
    if a.keys() != b.keys() or any(not torch.equal(x, b[k]) for k, x in a.items()):
        raise ValueError("Training and integer outputs disagree")


@torch.no_grad()
def verify(model, images):
    model.forward(images, check=True)
    y = model.net(images)
    model.safety()
    if any(v.is_floating_point() for v in y.values()):
        raise ValueError("Expected integer-only outputs")
    return y


@torch.no_grad()
def validate(model, x, target, dev):
    values = []
    for idx in dev.split(BATCH):
        out = model.forward(x[idx])
        values.append(torch.stack(loss(out, target, idx, 0, False)) * len(idx))
    value, rate = (torch.stack(values).sum(0) / len(dev)).tolist()
    model.safety()
    if not 0 <= value < 1e5 or not 0 <= rate <= 1:
        raise ArithmeticError((value, rate))
    return {"vector_nmse": value, "changed_cell_fraction": rate}


def rates(arm):
    p = read(POSE / "pilot.json")
    best = min(p["trials"][arm[0]], key=lambda r: r["epochs"][-1]["vector_nmse"])
    if best["rates"] != p["selected"][arm[0]] or best["steps"] != 48:
        raise ValueError("Wrong learning rate screen")
    return tuple(best["rates"])


def params(arm, seed, learning):
    return {
        "mode": arm,
        "seed": seed,
        "input": read(POSE / "protocol.json")["inputs"][str(seed)]["cache"],
        "protocol": sha(POSE / "protocol.json"),
        "policy": policy(arm),
        "rates": list(learning),
        "batch": BATCH,
        "epochs": EPOCHS,
        "pilot": sha(POSE / "pilot.json"),
    }


@torch.no_grad()
def save(model, arm, seed, learning, details, images):
    bank = model.bank
    expected = verify(model, images)
    recipe = params(arm, seed, learning)
    fields = model.fields.copy()
    updated = {}
    for k, matrix in model.blocks.items():
        payload = matrix.packed()
        original = fields[k]
        if payload.keys() != original.keys() or any(
            not np.array_equal(payload[col], arr)
            for col, arr in original.items()
            if col not in ("stream", "mult")
        ):
            raise ValueError(("Changed alphabet, shift or storage", k))
        fields[k] = payload
        updated[k] = matrix.metric()
    registry = {}
    for method, zone in zip(components(arm, seed), ZONES, strict=True):
        selected = {k: v for k, v in fields.items() if bank.owners.get(k) == zone}
        layer = {bank.entries[k]["name"]: updated[k] for k in selected if k in updated}
        compact = {
            field: sum(r[field] for r in layer.values())
            for field in (
                "count",
                "groups",
                "changed_codes",
                "changed_multipliers",
                "changed_values",
                "saturated_offset",
            )
        }
        if (
            not compact["changed_values"]
            or bool(compact["changed_codes"]) == model.cfg["fixed_code"]
            or bool(compact["changed_multipliers"]) != model.cfg["vary_step"]
        ):
            raise ValueError(("Training controls not realized", zone, compact))
        info = {**recipe, "zone": zone}
        stats = {"layers": layer, "totals": compact}
        if not (bank.store / method).exists():
            bank.save(method, 4, selected, info, stats, regions=[zone])
        if (
            bank.info(method)["recipe"] != info
            or read(bank.store / method / "diagnostics.json") != stats
        ):
            raise ValueError("Inconsistent retraining")
        registry[zone] = {
            **compact,
            "matrices": len(layer),
            "sha256": bank.info(method)["sha256"],
        }
    child = key(arm, seed)
    restored = bank.components(child)
    if fields.keys() != restored.keys():
        raise ValueError("Missing restored weights")
    for k, src in fields.items():
        if src.keys() != restored[k].keys() or any(
            not np.array_equal(v, restored[k][f]) for f, v in src.items()
        ):
            raise ValueError(("Unexpected change outside study", k))
    same(expected, load(bank, child)(images))
    doc = {
        "tag": name(arm, seed),
        "key": child,
        "recipe": recipe,
        "regions": registry,
        "training": details,
    }
    write(POSE / "fits" / (name(arm, seed) + ".json"), doc)
    print(child, "all integer fields and Joint4 path verified", flush=True)


def fit(bank, arm, seed, learning, screen=False, preview=False):
    start = time.monotonic()
    x, target, tr, dev, _ = training(seed)
    if preview:
        tr, dev = tr[: 3 * BATCH], dev[:BATCH]
    probe = x[torch.cat([tr[:4], dev[:4]])]
    native = load(bank, policy(arm)["source"])
    with torch.no_grad():
        original = native(probe)
    model = Model(bank, native, arm)
    same(original, verify(model, probe))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    active = [
        (p, v)
        for p, v in zip((model.params_w, model.params_s), learning, strict=True)
        if p
    ]
    optimizer = torch.optim.Adam(
        [{"params": p, "lr": v} for p, v in active], eps=1.0e-10, foreach=False
    )
    result = {
        "rates": list(learning),
        "steps": 0,
        "epochs": [],
        "fit": len(tr),
        "check": len(dev),
    }
    history = result["epochs"]
    seen = set()
    for epoch in range((1 if screen else EPOCHS) + 1):
        if epoch:
            order = tr[torch.randperm(len(tr), device="cuda", generator=gen)]
            if screen:
                order = order[: 48 * BATCH]
            seen.update(order.tolist())
            for group, (_, lr) in zip(optimizer.param_groups, active, strict=True):
                group["lr"] = lr * (1 - 0.85 * (epoch - 1) / EPOCHS)
            for j, idx in enumerate(order.split(BATCH)):
                optimizer.zero_grad(set_to_none=True)
                out = model.forward(x[idx], check=(epoch == 1 and j == 0))
                penalty, _ = loss(out, target, idx, 0, False)
                penalty.backward()
                if j == 0:
                    if any(t.grad is None for t in model.params):
                        raise ArithmeticError("Disconnected parameter")
                    if epoch == 1:
                        for matrices in (model.params_s, model.params_w):
                            if matrices and not all(
                                torch.stack(
                                    [v.grad.count_nonzero() > 0 for v in matrices]
                                ).tolist()
                            ):
                                raise ArithmeticError("Missing gradient in a matrix")
                torch.nn.utils.clip_grad_norm_(
                    model.params, 1.0, error_if_nonfinite=True, foreach=False
                )
                optimizer.step()
                model.clamp_steps()
                result["steps"] += 1
        row = validate(model, x, target, dev)
        history.append(row)
        print(
            arm,
            seed,
            learning,
            epoch,
            result["steps"],
            row,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    result["scans"] = model.safety()
    if preview:
        verify(model, probe)
        for matrix in model.blocks.values():
            matrix.packed()
        return result
    if screen:
        if result["steps"] != 48:
            raise ValueError("Incomplete pilot")
        verify(model, probe)
        return result
    if len(seen) != len(tr) or result["steps"] != math.ceil(len(tr) / BATCH) * EPOCHS:
        raise ValueError("Unbalanced sample counts")
    save(model, arm, seed, learning, result, probe)
    return result


def pilot():
    bank = bank_at()
    parents(bank)
    trials = {}
    chosen = {}
    for arm in ("uj", "dm"):
        results = []
        for i, lr in enumerate(PILOTS):
            path = POSE / "short" / (arm + str(i) + ".json")
            if path.is_file():
                stored = read(path)
                if (
                    stored["protocol"] != sha(POSE / "protocol.json")
                    or tuple(stored["trial"]["rates"]) != lr
                ):
                    raise ValueError("Changed tuning protocol")
                trial = stored["trial"]
            else:
                trial = fit(bank, arm, SEEDS[0], lr, True)
                write(path, {"protocol": sha(POSE / "protocol.json"), "trial": trial})
            results.append(trial)
        if len({r["epochs"][0]["vector_nmse"] for r in results}) != 1:
            raise ValueError("Pilot mismatch")
        trials[arm[0]] = results
        chosen[arm[0]] = min(results, key=lambda r: r["epochs"][-1]["vector_nmse"])[
            "rates"
        ]
    write(
        POSE / "pilot.json",
        {"trials": trials, "selected": chosen, "protocol": sha(POSE / "protocol.json")},
    )


def checked(arm, seed, bundle=False):
    tag = name(arm, seed)
    fit = read(POSE / "fits" / (tag + ".json"))
    if fit["recipe"] != params(arm, seed, rates(arm)) or fit["key"] != key(arm, seed):
        raise ValueError("Unverified M04 trial")
    folder = POSE / "models" / tag
    if bundle:
        m = read(folder / "model.json")
        check = read(POSE / "confirmation" / (fit["key"] + ".json"))
        if (
            m["key"] != fit["key"]
            or m["qms"] != sha(folder / "runtime/models" / (tag + ".qms"))
            or check["payload_sha256"] != m["raw"]["payload_sha256"]
            or check["saturations"]
            or check["joint_group"] != 4
            or any(
                m["raw"]["bank_hashes"][k] != fit["regions"][zone]["sha256"]
                for k, zone in zip(components(arm, seed), ZONES, strict=True)
            )
        ):
            raise ValueError("Changed pose model")
    return tag, folder


def main():
    if sys.argv[1:2] == ["pair"]:
        from .combination import score

        return score(*sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["probe", "pilot", "fit", "pack", "pose"])
    p.add_argument("arm", nargs="?", choices=ARMS)
    p.add_argument("seed", nargs="?", choices=SEEDS, type=int)
    a = p.parse_args()
    arm, seed = a.arm, a.seed
    if a.action != "probe" and not (POSE / "protocol.json").exists():
        raise ValueError("Register the study before training")
    if a.action in ("probe", "pilot", "fit"):
        from adaptive.m04_data import prepare

        prepare()
        torch.manual_seed(seed or SEEDS[0])
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.action == "probe":
            bank = bank_at()
            receipt = {"parents": parents(bank)}
            for mode in ("uj", "db", "df", "us", "uw"):
                receipt[mode] = fit(bank, mode, SEEDS[0], PILOTS[1], True, True)
            write(POSE / "probe.json", receipt)
            return
        if a.action == "pilot":
            return pilot()
        return fit(bank_at(), arm, seed, rates(arm))
    if a.action == "pack":
        from adaptive.m04_data import prepare
        from final06.m04_study import score as confirm
        from final06.method_package import export_model

        prepare()
        torch.set_num_threads(2)
        tag, folder = checked(arm, seed)
        bank = bank_at()
        targets = [key(arm, seed)]
        if (arm, seed) == (ARMS[0], SEEDS[0]):
            targets.extend(START.values())
        checks = confirm(bank, targets, "confirmation")
        if any(
            r["data"]["input_sha256"]
            != read(POSE / "protocol.json")["confirmation"]["input_sha256"]
            for r in checks.values()
        ):
            raise ValueError("Changed annotated boxes")
        export_model(tag, "m04", targets[0], bank, folder)
        checked(arm, seed, True)
        return
    from final06.system_pose import run

    tag, folder = checked(arm, seed, True)
    run("compact", tag, bundle=folder)
    result = read(HERE / "scores" / ("compact-" + tag) / "proof.json")
    if (
        result["inputs"] != sha(HERE / "crops/compact/proof.json")
        or result["with_fp_opcode"] != 0
        or result["joint_group"] != 4
        or result["batch"] != 1
    ):
        raise ValueError("Changed compact pipeline")


if __name__ == "__main__":
    main()
