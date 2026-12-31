"""Fit the missing LSQ steps and evaluate the Readout on fixed C6 PTQ crops."""

import gc
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import readout_study as study


def calibrate(source):
    import numpy as np
    import torch
    from adaptive.grids import encode
    from archive import setup_env
    from calibrate import channels, measure
    from final06.protocol import read, sha, write
    from fit import lsq
    from pack_model import materialize_m04, release
    from region_fit import LEGACY, original
    from weight_grid import encode_adaptive, span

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
    keys = {k for k, z in source.owners.items() if z == study.REGION}
    recipe = {"source": "region_fit", "steps": 24, "lr": 0.025, "calibration": calib}
    # All ten Readout affine layers have measured input statistics and a bias.
    inventory = [
        row
        for row in read(source.origin.bank / "calibration.json")
        if row["region"] == study.REGION
    ]
    assert len(inventory) == 10
    for row in inventory:
        assert row["weighted"] and row["bias_corrected"]
        assert row["name"] in energy and row["name"] in means
    checked = {}
    # The 5b comparison includes every fitted bias as well as the 10 matrices.
    for tag in ("lsq5", *study.NEW):
        bits = study.CASES[tag][1]
        values, logs = {}, {}
        for k, region in source.matrices.items():
            if region != study.REGION:
                continue
            name = source.entries[k]["name"]
            w = named[name].detach().float().contiguous()
            d = span(w, name, "m04")
            q, m, s, shift, logs[name] = lsq(fmt, qat, w, d, energy[name], bits)
            values[k] = encode(q, m, shift, w, bits)
            bias = name[:-6] + "bias"
            correction = ((w - (q * s).view_as(w)) * means[name]).flatten(1).sum(1)
            fields, _ = encode_adaptive(
                named[bias].detach() + correction, bias, "m04", permit_tail=False
            )
            values[source.names[bias]] = {
                field: v for field, v in fields.items() if field != "tail"
            }
        assert values.keys() == keys
        if tag in study.NEW and not (study.CACHE / "bank" / tag).is_dir():
            source.save_region(tag, values, recipe, logs)
        saved = source.data(tag)
        for k, row in values.items():
            assert row.keys() == saved[k].keys()
            for field, value in row.items():
                np.testing.assert_array_equal(
                    value, saved[k][field], err_msg=f"{tag} {k} {field}"
                )
        checked[tag] = source.info(tag)["sha256"]
        print("Verified", tag, len(values), "Readout tensors", flush=True)
    write(
        study.CACHE / "fit.json",
        {"model": digest, "checked": checked, "recipe": recipe},
    )


def export(source, tag, folder, previous):
    from adaptive.storage import validate
    from final06.protocol import sha

    bits = 8 if tag == study.BASE else study.CASES[tag][1]
    assert source.info(tag)["bits"] == bits
    frozen = source.components(study.key(study.BASE))
    key = study.key(tag)
    for k, row in source.components(key).items():
        if source.owners.get(k) != study.REGION:
            assert row is frozen[k]
        else:
            assert row is source.cache[tag][k]
            if k in source.matrices:
                validate(row, bits, source.entries[k]["shape"])
    record = source.export(key, folder)
    source.verify_file(key, folder)
    assert record["payload_sha256"] == sha(folder / "weights.bin")
    if tag == study.BASE:
        assert record == previous["model"]
    return record


def sweep():
    plan, proof = study.reference()
    import numpy as np
    import torch
    from final06.protocol import read, sha, write
    from final06.system_pose import save
    from predict import BATCH, predict
    from study27.control import current

    rgb, _, signature = study.ss2d.inputs(plan, proof)
    write(study.WORK / "inputs.json", signature)
    print(current(), len(rgb), "YOLO C6 PTQ crops", flush=True)
    source = study.bank(plan, proof)
    fit = study.CACHE / "fit.json"
    if not fit.exists():
        with torch.no_grad():
            calibrate(source)
        gc.collect()
        torch.cuda.empty_cache()
    for tag, digest in read(fit)["checked"].items():
        assert source.info(tag)["sha256"] == digest
    previous = proof["results"][study.TRANSFORMER]
    with torch.inference_mode():
        pixels = torch.from_numpy(rgb.copy()).cuda()
        for i, tag in enumerate(study.RUNS, 1):
            start = monotonic()
            dest = study.RAW / (tag + ".json")
            data = dest.with_suffix(".npz")
            with TemporaryDirectory(dir=study.WORK) as temp:
                folder = Path(temp) / "model"
                model = export(source, tag, folder, previous)
                spec = {
                    "input": sha(study.WORK / "inputs.json"),
                    "model": model,
                    "batch": BATCH,
                    "joint_group": 4,
                }
                if dest.is_file():
                    old = read(dest)
                    assert old["spec"] == spec and old["outputs"] == sha(data)
                    continue
                print(current(), i, "/", len(study.RUNS), model["key"], flush=True)
                results, audit = predict(folder, pixels)
                if tag == study.BASE:
                    prior = study.PRIOR / "raw" / (study.TRANSFORMER + ".npz")
                    assert sha(prior) == previous["raw_sha256"]
                    with np.load(prior) as z:
                        assert set(z.files) == results.keys()
                        for name, value in results.items():
                            np.testing.assert_array_equal(value, z[name])
                    print("Verified N5 / N6 / H5 / W8", len(rgb), "crops", flush=True)
                save(data, results)
                write(dest, dict(spec=spec, outputs=sha(data), **audit))
                print(
                    current(), tag, "seconds", round(monotonic() - start, 1), flush=True
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    os.environ.pop("DISABLE_PTXAS_OPT", None)
    study.ss2d.backbone_plan()
    from run import run, worker

    if sys.argv[1:] == ["worker"]:
        worker(sweep)
    elif not sys.argv[1:]:
        study.CACHE.mkdir(exist_ok=True)
        targets = [
            study.CACHE / "fit.json",
            *(study.RAW / f"{m}.json" for m in study.RUNS),
        ]
        run(study.WORK, targets, __file__)
    else:
        raise SystemExit("Run without arguments")
