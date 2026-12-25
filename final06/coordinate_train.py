"""Cache fit-only calibration, train the M04 arms and export integer students."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from adaptive import m04_data, m04_qat
from adaptive.m04_local import indices, teacher
from adaptive.m04_readout import load
from m04_integer import U

from . import site_plan as prev
from .coordinate_loss import PixelReader, calibration, objective, residual
from .coordinate_plan import (
    ARMS,
    OUT,
    PARENT,
    RATIO,
    SEEDS,
    SIGMAS,
    folder,
    inputs,
    key,
    label,
    score_dir,
    training,
    validate,
)
from .m04_study import score
from .protocol import BASE, read, sha, write
from .site_readout import coordinates, gather, inspect
from .site_train import bank_at
from .system_eval import HERE, scoring
from .system_pose import inputs as system_inputs
from .system_pose import run, save
from .thesis_cells import digest


def crops_with_geometry(seed, size, dest):
    raw = m04_data.raw_rgb
    geometry = []

    def capture(batch):
        for s in batch["data_samples"]:
            ann = s.raw_ann_info
            if (ann["id"], ann["image_id"], tuple(s.input_size)) != (
                s.id,
                s.img_id,
                (192, 256),
            ):
                raise ValueError("Annotation/crop mismatch")
            geometry.append((s.id, s.input_scale, ann["area"]))
        return raw(batch)

    with (
        patch.object(m04_data, "study", lambda tag: dest),
        patch.object(m04_data, "raw_rgb", capture),
    ):
        crops, info = m04_data.fit_crops(size, seed, True)
    if [int(x[0]) for x in geometry] != info["ids"]:
        raise ValueError("Changed order")
    scale = np.asarray([x[1] for x in geometry]) / (192, 256)
    area = np.asarray([x[2] for x in geometry])
    if scale.shape != (size, 2) or not (np.all(area > 0) and np.all(scale > 0)):
        raise ValueError("Invalid crop geometry")
    factor = scale / np.sqrt(area[:, None])
    if not np.isfinite(factor).all():
        raise ValueError("Non-finite normalized scale")
    return crops, info, torch.as_tensor(factor, dtype=torch.float32)


@torch.no_grad()
def prepare_features(bank, crops, fit):
    ref = teacher(bank, crops)
    net = load(bank, BASE)
    q, v, prob, _ = ref
    table = torch.cat(
        [
            coordinates(net, (a * U).int(), (b * U).int())
            for a, b in zip(q.split(32), v.split(32), strict=True)
        ]
    )
    truth, first = inspect(net, crops[0].cuda())
    if not torch.equal(table[:32], first) or not torch.equal(
        prob[:32].argmax(-1), truth["selected"]
    ):
        raise ValueError("W8 targets disagree with Joint4")
    parent = m04_qat.Student(bank, load(bank, PARENT), PARENT, True)
    pixels = torch.cat(crops).cuda()
    batches = [
        parent.forward(pixels[i], check=j == 0) for j, i in enumerate(fit.split(32))
    ]
    features = tuple(torch.cat(x) for x in zip(*batches, strict=True))
    if any(int(s.counts[0]) for s in parent.paths.values()):
        raise ArithmeticError("Parent SS2D saturation")
    return pixels, ref, table, features


def check_pixel_path(reader, features, pixels, table, fit):
    idx = fit[:32]
    q, v, mass = [x[: len(idx)].detach().clone().requires_grad_() for x in features]
    site = mass.detach().argmax(-1)
    truth, all_sites = inspect(reader.net, pixels[idx])
    xy = reader.pixels(q, v, site)
    if (
        not torch.equal(xy * 128, truth["xy"])
        or not torch.equal(site, truth["selected"])
        or not torch.equal(xy * 128, gather(all_sites, site))
    ):
        raise ValueError("Student readout differs from Joint4")
    delta = residual(reader, (q, v, mass), table, idx)
    qg, vg, mg = torch.autograd.grad(
        delta.square().mean(), (q, v, mass), allow_unused=True
    )
    used = (site[..., None] == torch.arange(48, device=v.device)).any(dim=1)
    if (
        mg is not None
        or vg[~used].count_nonzero()
        or not all(0 < float(g.norm()) < 1e7 for g in (qg, vg))
    ):
        raise ValueError("Gradient at wrong site or disconnected coordinate path")
    print("Exact Q7 pixels, fixed argmax, q/v gradient check", site.numel(), flush=True)


def prepare(seed, root, pilot=False):
    m04_data.prepare()
    torch.manual_seed(seed)
    bank = bank_at(root)
    size = 128 if pilot else 2048
    crops, info, scale = crops_with_geometry(seed, size, root / "inputs")
    scale = scale.cuda()
    fit, valid = indices(info)
    ids = info["image_ids"]
    if {ids[i] for i in fit.tolist()} & {ids[i] for i in valid.tolist()}:
        raise ValueError("Holdback overlap")
    if not pilot and info != read(prev.SITE / "inputs" / f"fit_{seed}_2048_plain.json"):
        raise ValueError("Different image inputs from vector controls")
    pixels, ref, table, parent = prepare_features(bank, crops, fit)
    hashes = [digest(t.cpu().numpy()) for t in ref]
    if (
        not pilot
        and hashes != read(prev.SITE / "inputs" / f"teacher-{seed}.json")["teacher"]
    ):
        raise ValueError("W8 vectors changed")
    reader = PixelReader(load(bank, PARENT))
    check_pixel_path(reader, parent, pixels, table, fit)
    sigma = scale.new_tensor(SIGMAS)
    settings = calibration(reader, parent, ref, table, fit, scale, sigma, RATIO)
    data = {
        "pixels": pixels,
        "table": table,
        "scale": scale,
        **dict(zip(("q", "v", "prob", "score"), ref, strict=True)),
    }
    path = root / "inputs" / f"seed-{seed}.npz"
    save(path, {k: t.cpu().numpy() for k, t in data.items()})
    record = {
        "seed": seed,
        "input": info["input_sha256"],
        "fit": len(fit),
        "check": len(valid),
        "teacher": hashes,
        "cache": sha(path),
        "calibration": settings,
        "plan": None if pilot else sha(OUT / "plan.json"),
    }
    write(path.with_suffix(".json"), record)
    print("Fit-only calibration", seed, settings, flush=True)


def fit_model(seed, arm, root, pilot=False):
    m04_data.prepare()
    torch.manual_seed(seed)
    bank = bank_at(root)
    cfg = root / "inputs" / f"seed-{seed}.json"
    record = read(cfg)
    size = 128 if pilot else 2048
    info = read(root / "inputs" / f"fit_{seed}_{size}_plain.json")
    if (
        record["cache"] != sha(cfg.with_suffix(".npz"))
        or info["input_sha256"] != record["input"]
        or (not pilot and record["plan"] != sha(OUT / "plan.json"))
    ):
        raise ValueError("Training inputs changed")
    with np.load(cfg.with_suffix(".npz"), allow_pickle=False) as f:
        pixels, table, scale, *ref = [
            torch.from_numpy(f[k]).cuda()
            for k in ("pixels", "table", "scale", "q", "v", "prob", "score")
        ]
    reader = PixelReader(load(bank, BASE))
    loss = objective(
        reader,
        arm,
        table,
        scale,
        scale.new_tensor(SIGMAS),
        record["calibration"],
        ref[2],
    )
    with patch.object(m04_qat, "loss", loss):
        child = m04_qat.optimize(
            bank,
            PARENT,
            label(seed, arm),
            "v",
            1 if pilot else 8,
            pixels,
            ref,
            info,
            32,
        )
    if child != key(seed, arm):
        raise ValueError(child)
    d = read(bank.store / child.split("_")[0] / "diagnostics.json")
    changes = [
        read(bank.store / m / "diagnostics.json")["changed"]
        for m in child.split("_")[:3]
    ]
    if not pilot:
        prior = read(prev.training(seed, "vector"))["diagnostics"]
        if (
            any(
                prior[k] != d[k]
                for k in ("fit", "check", "per_epoch", "optimizer_steps")
            )
            or prior["epochs"][0] != d["epochs"][0]
            or len(d["epochs"]) != 9
        ):
            raise ValueError("Initial validation or training budget changed")
    receipt = {
        "key": child,
        "mode": arm,
        "seed": seed,
        "start": PARENT,
        "hashes": {m: bank.info(m)["sha256"] for m in child.split("_")},
        "input": record["input"],
        "calibration": sha(cfg),
        "plan": record["plan"],
        "lambda": record["calibration"]["lambda"][arm],
        "diagnostics": d,
        "changed_by_region": changes,
    }
    print(
        "Restored",
        child,
        "epoch",
        d["retained"],
        "changed multipliers",
        changes,
        flush=True,
    )
    if not pilot:
        write(training(seed, arm), receipt)
    return receipt


def verified(seed, arm):
    path = folder(seed, arm)
    spec = read(path / "model.json")
    name = label(seed, arm)
    receipt = read(training(seed, arm))
    if (
        spec["profile"] != name
        or spec["key"] != key(seed, arm)
        or spec["anchored"]
        or receipt["plan"] != sha(OUT / "plan.json")
        or spec["manifest"] != sha(path / "runtime/SHA256SUMS")
        or spec["qms"] != sha(path / "runtime/models" / (name + ".qms"))
        or spec["check"]["manifest"] != spec["manifest"]
    ):
        raise ValueError("Inconsistent standalone model")
    for split in ("dev", "confirmation"):
        result = read(OUT / split / (spec["key"] + ".json"))
        if (
            spec["raw"]["payload_sha256"] != result["payload_sha256"]
            or receipt["hashes"] != result["bank_hashes"]
            or result["saturations"]
            or result["data"] != read(prev.PRIOR / split / (PARENT + ".json"))["data"]
        ):
            raise ValueError("Integer bank differs from scored model")
    return spec


def package(seed, arm):
    from .method_package import export_model

    m04_data.prepare()
    bank = bank_at(OUT)
    k = key(seed, arm)
    receipt = read(training(seed, arm))
    if (
        receipt["key"] != k
        or receipt["calibration"] != sha(inputs(seed))
        or receipt["hashes"] != {m: bank.info(m)["sha256"] for m in k.split("_")}
    ):
        raise ValueError("Changed weights or calibration")
    for split in ("dev", "confirmation"):
        score(bank, [k], split)
    export_model(label(seed, arm), "m04", k, bank, folder(seed, arm))
    verified(seed, arm)


def pilot():
    from .method_package import export_model
    from .queue import resources

    seed, arm = SEEDS[0], "xy"
    name = label(seed, arm)
    with TemporaryDirectory(dir=OUT) as d:
        root = Path(d)
        prepare(seed, root, True)
        rec = fit_model(seed, arm, root, True)
        if (
            not all(rec["changed_by_region"])
            or rec["diagnostics"]["optimizer_steps"] != 3
        ):
            raise ValueError("Pilot did not update all three regions")
        dest = root / "model"
        export_model(name, "m04", rec["key"], bank_at(root), dest)
        run("compact", name, probe=True, bundle=dest)
        cfg = read(root / "inputs" / f"seed-{seed}.json")
        proof = read(dest / "model.json")
        write(
            OUT / "pilot.json",
            {
                "plan": sha(OUT / "plan.json"),
                "device": resources()["name"],
                "receipt": rec,
                "calibration": cfg["calibration"],
                "probe": 5,
                "verified": proof["check"],
                "max_memory": torch.cuda.max_memory_allocated(),
            },
        )


@torch.inference_mode()
def reference_grid():
    """One independent evaluation table. Never consumed by the training jobs."""
    from .thesis_replay import load_pose

    rgb, geom, crops = system_inputs("compact")
    cached, proof = load_pose("w8")
    if len(rgb) != 10750 or proof["inputs"] != crops:
        raise ValueError("Wrong W8 crops")
    net = load(bank_at(OUT), BASE)
    parts = []
    decode = scoring()[2].decode
    for i in range(0, len(rgb), 16):
        sl = slice(i, i + 16)
        out, table = inspect(net, torch.from_numpy(rgb[sl].copy()).cuda())
        pred = {"xy": out["xy"].float() / 128, "score": out["score"].float() / 32768}
        kp = decode(None, "m04", pred, geom["center"][sl], geom["scale"][sl])
        np.testing.assert_array_equal(
            out["selected"].cpu().numpy(), cached["selected"][sl]
        )
        np.testing.assert_array_equal(kp, cached["kp"][sl])
        parts.append(table.cpu().numpy())
        if i % 1024 == 0:
            print("W8", i, len(rgb), flush=True)
    if int(net.counts[:, 0].sum()) or int(net.counts[:, 1].sum()) != len(rgb) * 847872:
        raise ValueError("W8 scan mismatch")
    path = OUT / "coco/w8.npz"
    save(path, {"grid": np.concatenate(parts)})
    write(
        path.with_suffix(".json"),
        {
            "inputs": crops,
            "qms": proof["qms"],
            "table": sha(path),
            "rows": len(rgb),
            "outputs": proof["outputs"],
            "plan": sha(OUT / "plan.json"),
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("pilot", "prepare", "fit", "pack", "score", "grid")
    )
    p.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    p.add_argument("arm", nargs="?", choices=list(ARMS))
    a = p.parse_args()
    if a.action in ("pilot", "pack", "score"):
        os.environ["DISABLE_PTXAS_OPT"] = "1"
    validate()
    if a.action == "pilot":
        return pilot()
    if read(OUT / "pilot.json")["plan"] != sha(OUT / "plan.json"):
        raise ValueError("Pilot belongs to a different plan")
    if a.action == "grid":
        return reference_grid()
    if a.action == "prepare":
        return prepare(a.seed, OUT)
    if a.action == "fit":
        return fit_model(a.seed, a.arm, OUT)
    if a.action == "pack":
        return package(a.seed, a.arm)
    spec = verified(a.seed, a.arm)
    run("compact", label(a.seed, a.arm), bundle=folder(a.seed, a.arm))
    proof = read(score_dir(a.seed, a.arm) / "proof.json")
    if (
        proof["qms"] != spec["qms"]
        or proof["with_fp_opcode"]
        or proof["scores"]["boxes"] != 10750
        or proof["inputs"] != sha(HERE / "crops/compact/proof.json")
    ):
        raise ValueError("B1 evidence mismatch")


if __name__ == "__main__":
    main()
