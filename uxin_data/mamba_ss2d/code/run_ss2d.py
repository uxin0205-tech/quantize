"""Complete the missing SS2D banks, then run SS2D on the fixed C6 PTQ crops."""

import gc
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from ss2d import (
    BACKBONE,
    BASE,
    CACHE,
    CASES,
    NEW,
    RAW,
    REF,
    RUNS,
    WORK,
    backbone_plan,
    bank,
    inputs,
    key,
    reference,
)


def check_region(source, tag, values):
    import numpy as np

    original = source.data(tag)
    assert values.keys() == {k for k, z in source.matrices.items() if z == "ss2d"}
    for k, row in values.items():
        assert row.keys() == original[k].keys()
        for field, val in row.items():
            np.testing.assert_array_equal(
                val, original[k][field], err_msg=f"{tag} {k} {field}"
            )
    print("Verified", tag, len(values), "SS2D matrices", flush=True)
    return source.info(tag)["sha256"]


def calibrate(source):
    import numpy as np
    import torch
    from adaptive.grids import encode
    from adaptive.m04_fit import Moments, mixture
    from adaptive.m04_temporal import BLENDS, update
    from adaptive.survey import unpack
    from archive import setup_env
    from calibrate import channels, measure
    from final06.protocol import read, sha, write
    from fit import lsq
    from pack_model import materialize_m04, release
    from region_fit import LEGACY, original
    from weight_grid import span

    setup_env("m04")
    torch.manual_seed(1219)
    info = source.origin.meta
    assert all(sha(LEGACY / k) == v for k, v in info["reference_sha256"].items())
    assert info["steps"] == 24 and info["adam_lr"] == 0.025
    fmt, qat, _ = original()
    net, digest, _ = release("m04")
    assert digest == info["source_sha256"]
    materialize_m04(net)
    samples, calib = measure(net, "m04", 128, seed=1219, scan_inputs=True)
    assert calib == info["calibration"]
    energy, means = channels(net, samples)
    del samples
    named = dict(net.named_parameters())
    matrices = {
        k: source.entries[k]["name"] for k, z in source.matrices.items() if z == "ss2d"
    }
    assert len(matrices) == 21 and not set(matrices.values()).intersection(means)
    hashes = {}

    def record(tag, values, recipe, logs):
        if tag in NEW and not (CACHE / "bank" / tag).is_dir():
            source.save_region(tag, values, recipe, logs)
        hashes[tag] = check_region(source, tag, values)

    # Replay LSQ5 on the identical training split before extending its step fit.
    for b in (5, 6, 7):
        values, logs = {}, {}
        for k, name in matrices.items():
            w = named[name].detach().float().contiguous()
            d = span(w, name, "m04")
            e = energy[name] if name in energy else w.new_ones(())
            q, m, _, shift, log = lsq(fmt, qat, w, d, e, b)
            values[k] = encode(q, m, shift, w, b)
            logs[name] = log
        record(
            f"lsq{b}",
            values,
            {"source": "region_fit", "steps": 24, "lr": 0.025, "calibration": calib},
            logs,
        )

    # M uses the SS2D scan sensitivity from training crops, including off-diagonal
    # terms between positions. It adjusts eight projection matrices of T.
    stats = Moments(source)
    folder = source.root / "temporal"
    meta = read(folder / "summary.json")
    assert meta["teacher"] == source.hashes["w8"]
    assert meta["inputs"] == {
        k: v["input_sha256"] for k, v in stats.meta["data"].items()
    }
    assert sha(folder / "moments.npz") == meta["sha256"]
    kind, fraction = BLENDS["m"]
    assert (kind, fraction) == ("time", 0.95)
    with np.load(folder / "moments.npz") as z:
        temporal = dict(z)
    for b in (6, 7):
        parent = f"t{b}"
        start = source.data(parent)
        values = {k: start[k] for k in matrices}
        logs = {}
        for k, name in matrices.items():
            if name.endswith((".x_proj_weight", ".dt_projs_weight")):
                w = named[name].detach().float().contiguous()
                raw, _ = mixture(stats.gather(k), "flat")
                gram = unpack(temporal, k + "_" + kind)
                values[k], logs[k] = update(w, start[k], raw, gram, fraction, b)
        assert len(logs) == 8
        recipe = {
            "parent": parent,
            "kernel": kind,
            "fraction": fraction,
            "source": meta["sha256"],
            "sweeps": 2,
            "ridge": 0.1,
        }
        if b == 6:
            assert recipe == source.info("m6")["recipe"]
        record(f"m{b}", values, recipe, logs)
    write(
        CACHE / "fit.json",
        {
            "model": digest,
            "checked": hashes,
            "calibration": calib,
            "temporal": meta,
            "parent": source.info("t7")["sha256"],
        },
    )


def export(source, tag, folder, proof):
    from adaptive.storage import validate
    from final06.protocol import read, sha

    model = key(tag)
    bits = 8 if tag == BASE else CASES[tag][1]
    assert source.info(tag)["bits"] == bits
    frozen = source.components(key(BASE))
    for k, fields in source.components(model).items():
        if source.owners.get(k) == "ss2d":
            assert fields is source.cache[tag][k]
            validate(fields, bits, source.entries[k]["shape"])
        else:
            assert fields is frozen[k]
    record = source.export(model, folder)
    source.verify_file(model, folder)
    assert record["payload_sha256"] == sha(folder / "weights.bin")
    if tag == BASE:
        assert record == proof["results"][BACKBONE]["model"]
    elif tag in NEW:
        assert record["bank_hashes"][tag] == read(CACHE / "fit.json")["checked"][tag]
    else:
        archive = read(source.root / "dev" / f"w8_{tag}_w8_w8.json")
        assert record["bank_hashes"][tag] == archive["bank_hashes"][tag]
    return record


def sweep():
    plan, proof = reference()
    import numpy as np
    import torch
    from final06.protocol import read, sha, write
    from final06.system_pose import save
    from predict import BATCH, predict
    from study27.control import current

    rgb, _, signature = inputs(plan, proof)
    write(WORK / "inputs.json", signature)
    source = bank(plan, proof)
    if not (CACHE / "fit.json").exists():
        with torch.no_grad():
            calibrate(source)
        gc.collect()
        torch.cuda.empty_cache()
    print(current(), "C6 PTQ", len(rgb), f"crops, fixed {BACKBONE.upper()}", flush=True)
    with torch.inference_mode():
        pixels = torch.from_numpy(rgb.copy()).cuda()
        for i, tag in enumerate(RUNS, 1):
            start = monotonic()
            dest = RAW / (tag + ".json")
            data = dest.with_suffix(".npz")
            with TemporaryDirectory(dir=WORK) as tmp:
                folder = Path(tmp) / "model"
                model = export(source, tag, folder, proof)
                spec = {
                    "input": sha(WORK / "inputs.json"),
                    "model": model,
                    "batch": BATCH,
                    "joint_group": 4,
                }
                if dest.is_file():
                    old = read(dest)
                    assert old["spec"] == spec and old["outputs"] == sha(data)
                    continue
                print(current(), i, "/", len(RUNS), model["key"], flush=True)
                results, audit = predict(folder, pixels)
                if tag == BASE:
                    # Require identical integer predictions for every crop of the
                    # previous Backbone run, before testing the lower SS2D bit widths.
                    prior = plan.WORK / "raw" / (BACKBONE + ".npz")
                    assert sha(prior) == proof["results"][BACKBONE]["raw_sha256"]
                    with np.load(prior) as z:
                        assert set(z.files) == results.keys()
                        for field, value in results.items():
                            np.testing.assert_array_equal(value, z[field])
                save(data, results)
                write(dest, dict(spec=spec, outputs=sha(data), **audit))
                print(
                    current(), tag, "seconds", round(monotonic() - start, 1), flush=True
                )


def sequential():
    """Finish and score Backbone before using its selected Backbone as the SS2D control."""
    import predict

    if not (REF / "results.csv").is_file():
        cmd = [sys.executable, "-B", "-u", str(REF / "code/report.py"), "--follow"]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        with subprocess.Popen(cmd, env=env) as scoring:
            try:
                predict.sweep()
                if scoring.wait():
                    raise RuntimeError("Backbone scoring failed")
            finally:
                if scoring.poll() is None:
                    scoring.terminate()
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    sweep()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    os.environ.pop("DISABLE_PTXAS_OPT", None)
    plan = backbone_plan()
    from run import run, worker

    if sys.argv[1:] == ["worker"]:
        worker(sequential)
    elif not sys.argv[1:]:
        CACHE.mkdir(exist_ok=True)
        targets = [
            CACHE / "fit.json",
            *(RAW / f"{m}.json" for m in RUNS),
        ]
        run(WORK, targets, __file__)
    else:
        raise SystemExit("Run without arguments")
