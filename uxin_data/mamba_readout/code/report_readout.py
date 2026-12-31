"""Score all views on CPU and compare each Readout with the same W8 reference."""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import readout_study as study


def sample(tag):
    # The COCO evaluator adds a second report.py to the parent's import path.
    # Resolve the shared MambaPose helper first in each spawned process.
    sys.path.insert(0, str(study.ss2d.REF / "code"))
    from compare import sample as bootstrap

    return bootstrap(study.WORK, tag)


def readout_diagnostics(tag, reference):
    """Report changes of the selected cell separately from labelled joint accuracy."""
    from final06.system_eval import BASE

    with np.load(study.RAW / (tag + ".npz")) as pack:
        indices = pack["selected"]
    assert indices.shape == reference.shape == (11008, 17)
    changed = int(np.count_nonzero(indices != reference))
    table = study.WORK / "scores" / tag / (BASE + "-joints.csv")
    with table.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    (total,) = (r for r in rows if r["joint"] == "all")
    labelled, hits = int(total["labelled"]), int(total["hits"])
    assert labelled == sum(int(r["labelled"]) for r in rows[:17]) == 68215
    assert hits == sum(int(r["hits"]) for r in rows[:17])
    return {
        "cell_changes_vs_W8": changed,
        "cell_change_percent": 100 * changed / reference.size,
        "labelled_joints": labelled,
        "correct_joints": hits,
        "PCK_all": 100 * hits / labelled,
    }


def paired(results, jobs):
    """Use the same 10,000 draws of sorted validation image IDs for every model."""
    from study27.resampling import DRAWS, SEED

    samples = {}
    for tag, job in jobs.items():
        matches, draws = job.result()
        assert matches == results[tag]["matches_sha256"]
        assert draws.shape == (DRAWS + 1,) and abs(draws[0] - results[tag]["AP"]) < 1e-7
        samples[tag] = draws[1:]
    baseline = results[study.BASE]
    with np.load(study.RAW / (study.BASE + ".npz")) as pack:
        reference = pack["selected"]
    control = readout_diagnostics(study.BASE, reference)
    rows = []
    for tag in study.CASES:
        row = results[tag]
        delta = samples[tag] - samples[study.BASE]
        low, high = np.quantile(delta, [0.025, 0.975])
        aux = readout_diagnostics(tag, reference)
        rows.append(
            {
                "readout": tag.upper(),
                "AP": row["AP"],
                "AP_W8": baseline["AP"],
                "delta_AP_vs_W8": row["AP"] - baseline["AP"],
                "delta_AP_95_low": low,
                "delta_AP_95_high": high,
                "model_bytes": row["model"]["model_bytes"],
                "bytes_saved_vs_W8": baseline["model"]["model_bytes"]
                - row["model"]["model_bytes"],
                **aux,
                "correct_joints_minus_W8": aux["correct_joints"]
                - control["correct_joints"],
            }
        )
    with (study.DEST / "comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "draws": DRAWS,
        "seed": SEED,
        "unit": "image",
        "percentiles": [2.5, 97.5],
    }, control


def main(follow):
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    plan, proof = study.reference()
    from final06.protocol import read, sha
    from predict import BATCH
    from report import await_file, publish, score

    await_file(study.WORK / "inputs.json", follow)
    _, geo, signature = study.ss2d.inputs(plan, proof)
    assert signature == read(study.WORK / "inputs.json")
    await_file(study.CACHE / "fit.json", follow)
    fit = read(study.CACHE / "fit.json")
    source = study.bank(plan, proof)
    assert set(fit["checked"]) == {"lsq5", *study.NEW}
    for tag, digest in fit["checked"].items():
        assert source.info(tag)["sha256"] == digest
    results, jobs = {}, {}
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        for tag in study.RUNS:
            await_file(study.RAW / (tag + ".json"), follow)
            row = score(
                tag, geo, signature, source, work=study.WORK, model_key=study.key
            )
            if tag == study.BASE:
                assert row == proof["results"][study.TRANSFORMER]
            results[tag] = row
            jobs[tag] = pool.submit(sample, tag)
        intervals, control = paired(results, jobs)

    evidence = {
        **signature,
        "batch": BATCH,
        "joint_group": 4,
        "no_flip": True,
        "backbone": study.BACKBONE,
        "ss2d": study.SS2D,
        "transformer": study.TRANSFORMER,
        "transformer_report_sha256": sha(study.REF / "provenance.json"),
        "identical_baseline_crops": signature["crops"]["n"],
        "w8": results.pop(study.BASE),
        "fits": fit,
        "bootstrap": intervals,
        "w8_diagnostics": control,
        "engine": {
            **proof["engine"],
            "final06/joint4.py": sha(plan.ENGINE / "final06/joint4.py"),
        },
        "code": {
            p: sha(study.CODE / p)
            for p in (
                "readout_study.py",
                "run_readout.py",
                "report_readout.py",
            )
        },
        "ss2d_compare_sha256": sha(study.transformer.REF / "code/compare.py"),
        "results": results,
    }
    publish(study.DEST, study.CASES, evidence, study.REGION)
    print(
        "Verified",
        len(results),
        "Readout evaluations against Transformer H5.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--follow", action="store_true", help="Score each prediction as it arrives"
    )
    main(parser.parse_args().follow)
