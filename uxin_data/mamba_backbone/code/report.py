"""Use the project's COCO evaluator for each immutable C6 PTQ prediction set."""

import argparse
import contextlib
import csv
import io
import os
import time
from functools import cache

import numpy as np
from plan import (
    CASES,
    CHECK,
    CODE,
    DEST,
    ENGINE,
    METRICS,
    NEW,
    ORIGIN,
    PROFILE,
    RUNS,
    SYS,
    WORK,
    bank,
    inputs,
    key,
)
from predict import BATCH, RAW


def await_file(path, follow):
    if follow and not path.exists():
        print("Waiting for", path.parent.name, path.name, flush=True)
        while not path.exists():
            time.sleep(5)
    if not path.is_file():
        raise FileNotFoundError(path)


def decoded(geo, data):
    import torch
    from final06 import system_eval as se

    poses = se.scoring()[2]
    with np.load(data) as z:
        assert z["xy"].dtype == z["score"].dtype == np.int16
        assert z["selected"].min() >= 0 and z["selected"].max() < 48
        output = {
            "xy": torch.from_numpy(z["xy"]).float() / 128,
            "score": torch.from_numpy(z["score"]).float() / 32768,
        }
        result = dict(geo)
        result["selected"] = z["selected"].astype(np.uint8)
        result["kp"] = poses.decode(
            None, "m04", output, result.pop("center"), result.pop("scale")
        )
    return result


@cache
def val_ids():
    from final06 import system_eval as se
    from final06.protocol import read

    ids = sorted(im["id"] for im in read(se.LABELS)["images"])
    assert len(set(ids)) == len(ids) == 5000
    return ids


def score(method, geo, signature, source, *, work=WORK, model_key=key):
    from final06 import system_eval as se
    from final06.protocol import read, sha
    from final06.system_pose import save

    meta = read(work / "raw" / (method + ".json"))
    model = meta["spec"]["model"]
    data = work / "raw" / (method + ".npz")
    assert meta["outputs"] == sha(data)
    assert meta["spec"]["input"] == sha(work / "inputs.json")
    assert meta["spec"]["joint_group"] == 4 and meta["spec"]["batch"] == BATCH
    assert sum(n for _, n in meta["scans"]) == 847872 * signature["crops"]["n"]
    assert all(s == 0 for s, _ in meta["scans"])
    assert all("float" not in dtype for dtype in meta["types"])
    if method != CHECK:
        assert model["key"] == model_key(method)
        assert list(model["policy"].values()) == model_key(method).split("_")
        assert model["bank_hashes"] == {
            m: source.info(m)["sha256"] for m in set(model["policy"].values())
        }
        if work == WORK and method not in NEW:
            old = read(ORIGIN / "dev" / (key(method) + ".json"))
            assert model["payload_sha256"] == old["payload_sha256"]
    d = decoded(geo, data)
    folder = work / "scores" / method
    out = folder / "outputs.npz"
    summary = folder / (se.BASE + "-scores.json")
    if not summary.exists():
        save(out, d)
        with contextlib.redirect_stdout(io.StringIO()):
            se.official(folder, d, sha(out))
    else:
        with np.load(out) as stored:
            assert set(stored.files) == set(d)
            for name, value in d.items():
                np.testing.assert_array_equal(stored[name], value)
    receipt = read(summary)
    matches = folder / (se.BASE + "-matches.npz")
    assert receipt["source_sha"] == sha(out) and receipt["matches_sha"] == sha(matches)
    assert receipt["annotations_sha"] == signature["annotations"]
    result = receipt["result"]
    assert result["images"] == 5000 and result["boxes"] == signature["crops"]["n"]
    assert result["box_threshold"] == 0.25
    with np.load(matches) as f:
        pack = dict(f)
    np.testing.assert_array_equal(np.unique(pack["image_ids"]), val_ids())
    for metric, levels in zip(METRICS, (slice(None), [0], [5]), strict=True):
        sub = {**pack, "tp": pack["tp"][levels], "fp": pack["fp"][levels]}
        value = se.scoring()[1].weighted_ap(sub)
        assert abs(value - result[metric]) < 1e-7 and 0 <= value <= 100
    print(method, *(round(result[k], 4) for k in METRICS), flush=True)
    return {
        **{k: result[k] for k in METRICS},
        "after_nms": result["after_nms"],
        "receipt_sha256": sha(summary),
        "matches_sha256": receipt["matches_sha"],
        "outputs_sha256": sha(out),
        "raw_sha256": meta["outputs"],
        "model": model,
        "scans": meta["scans"],
    }


def check_b1(reference, follow):
    from final06.protocol import read, sha
    from pipeline import REGISTRY, validate

    folder = SYS / "scores" / f"{PROFILE}-{CHECK}"
    proof = folder / "proof.json"
    await_file(proof, follow)
    checked = validate(PROFILE, "pose", read(REGISTRY)["cases"][PROFILE])
    with (
        np.load(folder / "outputs.npz") as single,
        np.load(WORK / "scores" / CHECK / "outputs.npz") as batch,
    ):
        assert set(single.files) == set(batch.files)
        for k in single.files:
            np.testing.assert_array_equal(batch[k], single[k], err_msg=k)
    assert all(checked[k] == reference[k] for k in METRICS)
    return {
        "profile": CHECK,
        "proof_sha256": sha(proof),
        "identical_crops": checked["boxes"],
    }


def main(follow):
    from final06.protocol import read, sha

    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    await_file(WORK / "inputs.json", follow)
    _, geo, signature = inputs()
    assert signature == read(WORK / "inputs.json")
    source = bank()
    runs = {}
    for method in RUNS:
        await_file(RAW / (method + ".json"), follow)
        runs[method] = score(method, geo, signature, source)
    control = check_b1(runs.pop(CHECK), follow)
    baseline = runs.pop("w8")
    evidence = {
        **signature,
        "batch": BATCH,
        "joint_group": 4,
        "no_flip": True,
        "b1_check": control,
        "w8": baseline,
        "fits": read(WORK / "fit.json"),
        "engine": {
            p: sha(ENGINE / p)
            for p in (
                "m04_integer.py",
                "integer_ops.py",
                "final06/pose_reader.py",
                "final06/system_eval.py",
                "adaptive/graph_replay.py",
                "adaptive/m04_lsq.py",
            )
        },
        "code": {
            p: sha(CODE / p) for p in ("plan.py", "fit.py", "predict.py", "report.py")
        },
        "results": runs,
    }
    publish(DEST, CASES, evidence, "backbone")


def publish(dest, cases, evidence, region):
    from final06.protocol import write

    baseline = evidence["w8"]
    assert baseline["model"]["policy"][region] == "w8"
    assert evidence["detector"]["profile"] == PROFILE and evidence["images"] == 5000
    assert evidence["crops"]["n"] == 11008 and evidence["detector"]["phase"] == "PTQ"
    table = []
    for tag, (method, b) in cases.items():
        rec = evidence["results"][tag]
        assert rec["model"]["policy"] == {**baseline["model"]["policy"], region: tag}
        table.append(
            {
                "bits": b,
                "method": method,
                **{k: rec[k] for k in METRICS},
                "delta_AP_vs_W8": rec["AP"] - baseline["AP"],
                "detector": PROFILE,
                "images": evidence["images"],
                "boxes": evidence["crops"]["n"],
                **rec["model"]["policy"],
                "run": rec["model"]["key"],
                "payload_sha256": rec["model"]["payload_sha256"],
            }
        )
    assert len(table) == len({r["payload_sha256"] for r in table}) == 24
    write(dest / "provenance.json", evidence, mutable=True)
    with (dest / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--follow", action="store_true", help="Score each run as it finishes"
    )
    main(parser.parse_args().follow)
