"""Score the SS2D sweep on CPU with the same COCO code as the preceding Backbone run."""

import argparse
import os

from ss2d import (
    BACKBONE,
    BASE,
    CACHE,
    CASES,
    CODE,
    DEST,
    METRICS,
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


def main(follow):
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    plan = backbone_plan()
    from final06.protocol import read, sha
    from predict import BATCH
    from report import await_file, publish, score

    await_file(WORK / "inputs.json", follow)
    await_file(CACHE / "fit.json", follow)
    plan, proof = reference()
    _, geo, signature = inputs(plan, proof)
    assert signature == read(WORK / "inputs.json")
    fit = read(CACHE / "fit.json")
    source = bank(plan, proof)
    for tag, digest in fit["checked"].items():
        assert source.info(tag)["sha256"] == digest
    for name, digest in proof["engine"].items():
        assert sha(plan.ENGINE / name) == digest
    results = {}
    for tag in RUNS:
        await_file(RAW / (tag + ".json"), follow)
        row = score(tag, geo, signature, source, work=WORK, model_key=key)
        if tag == BASE:
            prior = proof["results"][BACKBONE]
            assert all(row[m] == prior[m] for m in (*METRICS, "model", "after_nms"))
            assert row["raw_sha256"] == prior["raw_sha256"]
        elif tag not in NEW:
            old = read(source.root / "dev" / f"w8_{tag}_w8_w8.json")
            assert old["bank_hashes"][tag] == row["model"]["bank_hashes"][tag]
        results[tag] = row

    evidence = {
        **signature,
        "batch": BATCH,
        "joint_group": 4,
        "no_flip": True,
        "backbone": BACKBONE,
        "backbone_report_sha256": sha(REF / "provenance.json"),
        "backbone_code": proof["code"],
        "identical_baseline_crops": signature["crops"]["n"],
        "w8": results.pop(BASE),
        "fits": fit,
        "engine": {
            **proof["engine"],
            "adaptive/m04_temporal.py": sha(plan.ENGINE / "adaptive/m04_temporal.py"),
        },
        "code": {
            p: sha(CODE / p) for p in ("ss2d.py", "run_ss2d.py", "report_ss2d.py")
        },
        "results": results,
    }
    publish(DEST, CASES, evidence, "ss2d")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--follow", action="store_true", help="Score new predictions as they finish"
    )
    main(parser.parse_args().follow)
