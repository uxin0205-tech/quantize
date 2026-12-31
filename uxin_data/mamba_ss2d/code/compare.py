"""Pair the C6 PTQ SS2D runs by image ID, SS2D method and bit width."""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
from ss2d import (
    BACKBONE,
    BASE,
    CACHE,
    CASES,
    DEST,
    METRICS,
    PROFILE,
    RUNS,
    WORK,
    backbone_plan,
)

backbone_plan()
from final06 import system_eval as se
from final06.protocol import read, sha
from report import await_file, val_ids
from study27 import resampling

PRIOR = CACHE / f"{PROFILE}_h5"


def sample(folder, tag):
    source = folder / "scores" / tag
    weighted = se.scoring()[1].weighted_ap
    pack, scores, matches = resampling.verified(
        source, sha(source / "outputs.npz"), se.LABELS, weighted
    )
    np.testing.assert_array_equal(pack["image_ids"], val_ids())
    assert scores["boxes"] == 11008 and scores["box_threshold"] == 0.25
    # All runs use the same sorted IDs, seed and 10,000 whole-image draws.
    with patch.object(resampling, "ROOT", folder):
        draws = resampling.sampled(tag, pack, matches, weighted)
    print(folder.name, tag, "AP", round(draws[0], 5), flush=True)
    return matches, draws


def interval(a):
    return np.quantile(a[1:], [0.025, 0.975]).tolist()


def compare(old, new, futures):
    assert old["backbone"] == "h5" and new["backbone"] == BACKBONE == "n5"
    for field in (
        "detector",
        "crops",
        "annotations",
        "rom",
        "backbone_report_sha256",
        "threshold",
        "no_flip",
        "images",
        "fits",
    ):
        assert old[field] == new[field], field
    rows = []
    for tag in RUNS:
        method, bits = ("W", 8) if tag == BASE else CASES[tag]
        prev, curr = [p["w8"] if tag == BASE else p["results"][tag] for p in (old, new)]
        assert prev["model"]["key"] == f"h5_{tag}_w8_w8"
        assert curr["model"]["key"] == f"n5_{tag}_w8_w8"
        assert prev["model"]["bank_hashes"][tag] == curr["model"]["bank_hashes"][tag]
        for folder, record in ((PRIOR, prev), (WORK, curr)):
            digest, samples = futures[folder, tag].result()
            assert digest == record["matches_sha256"]
            assert abs(samples[0] - record["AP"]) < 1e-7
        a = futures[WORK, tag].result()[1]
        b = futures[PRIOR, tag].result()[1]
        low, high = interval(a - b)
        base_low, base_high = interval(a - futures[WORK, BASE].result()[1])
        rows.append(
            {
                "ss2d": method + str(bits),
                "H5_AP": prev["AP"],
                "N5_AP": curr["AP"],
                **{f"N5_minus_H5_{m}": curr[m] - prev[m] for m in METRICS},
                "N5_minus_H5_AP_95_low": low,
                "N5_minus_H5_AP_95_high": high,
                "N5_AP_minus_N5_W8_AP": curr["AP"] - new["w8"]["AP"],
                "N5_AP_minus_N5_W8_AP_95_low": base_low,
                "N5_AP_minus_N5_W8_AP_95_high": base_high,
            }
        )
    with (DEST / "backbone_delta.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(follow):
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    prior = read(PRIOR / "report/provenance.json")
    futures = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for folder in (PRIOR, WORK):
            for tag in RUNS:
                receipt = folder / "scores" / tag / (se.BASE + "-scores.json")
                await_file(receipt, follow)
                futures[folder, tag] = pool.submit(sample, folder, tag)
        for job in futures.values():
            job.result()
        await_file(DEST / "results.csv", follow)
        compare(prior, read(DEST / "provenance.json"), futures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    main(parser.parse_args().follow)
