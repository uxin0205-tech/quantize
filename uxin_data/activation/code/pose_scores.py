"""Project integer joints to the original frame and evaluate full paired COCO results."""

import argparse
import contextlib
import io
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from time import sleep
from unittest.mock import patch

import act_plan as p
import numpy as np
from final06 import system_eval as se
from sweep_pose import BATCH, OUT, crop_dir, dest, geometry, pairs


def score_dir(y, m):
    return OUT / y / "scores" / m


def record(y, m):
    return OUT / y / "results" / (m + ".json")


def decode(y, m):
    import torch

    path = dest(y, m)
    stamp = p.read(path)
    proof = stamp["design"]
    assert (
        proof["detector"] == y and proof["pose"] == m and proof["qms"] == p.QMS["m04"]
    )
    assert proof["batch"] == BATCH and proof["boxes"] == p.sha(
        crop_dir(y) / "proof.json"
    )
    assert stamp["raw"] == p.sha(path.with_suffix(".npz"))
    geo, crops = geometry(y, check_rgb=False)
    assert stamp["n"] == crops["n"]
    assert sum(n for _, n in stamp["scans"]) == 847872 * stamp["n"]
    assert all("float" not in v for v in stamp["types"])
    with np.load(path.with_suffix(".npz")) as z:
        output = {
            "xy": torch.from_numpy(z["xy"]).float() / 128,
            "score": torch.from_numpy(z["score"]).float() / 32768,
        }
        geo["selected"] = z["selected"].astype(np.uint8)
        geo["kp"] = se.scoring()[2].decode(
            None, "m04", output, geo.pop("center"), geo.pop("scale")
        )
    return geo


def evaluate(y, m):
    from final06.system_pose import save
    from study27 import resampling

    folder = score_dir(y, m)
    data = decode(y, m)
    check = folder / (se.BASE + "-scores.json")
    out = folder / "outputs.npz"
    if not check.exists():
        save(out, data)
        with contextlib.redirect_stdout(io.StringIO()):
            se.official(folder, data, p.sha(out))
    else:
        with np.load(out) as old:
            assert old.files and set(old.files) == set(data)
            for k, v in data.items():
                np.testing.assert_array_equal(old[k], v)
    metric = se.scoring()[1].weighted_ap
    a, row, stamp = resampling.verified(folder, p.sha(out), se.LABELS, metric)
    assert (
        row["images"] == 5000
        and row["boxes"] == len(data["ids"])
        and row["box_threshold"] == 0.25
    )
    np.testing.assert_array_equal(
        a["image_ids"], sorted(r["id"] for r in p.read(se.LABELS)["images"])
    )
    for tag, i in (("AP50", 0), ("AP75", 5)):
        np.testing.assert_allclose(
            metric({**a, "tp": a["tp"][[i]], "fp": a["fp"][[i]]}),
            row[tag],
            atol=1e-7,
            rtol=0,
        )
    if y == m == "input8":
        prior = p.read(p.PRIOR / "results/ptq.json")
        assert row == prior["result"]
        assert prior["audit"]["outputs_sha256"] == p.sha(out)
    print(
        p.current(),
        y,
        m,
        *(round(row[k], 4) for k in ("AP", "AP50", "AP75")),
        flush=True,
    )
    with patch.object(resampling, "ROOT", OUT / y):
        boot = resampling.sampled(m, a, stamp, metric)
    assert len(boot) == 10001 and abs(boot[0] - row["AP"]) < 1e-7
    sample = OUT / y / "auxiliary" / f"{m}-{stamp}-1213-10000.npy"
    if y == m == "input8":
        np.testing.assert_array_equal(
            boot[1:], np.load(p.PRIOR / "auxiliary" / prior["samples"])
        )
    p.write(
        record(y, m),
        {
            "detector": y,
            "pose": m,
            "result": row,
            "pairs": p.sha(dest(y, m)),
            "outputs": p.sha(out),
            "matches": stamp,
            "scores": p.sha(check),
            "joints": p.sha(folder / (se.BASE + "-joints.csv")),
            "images": p.sha(folder / (se.BASE + "-images.csv")),
            "sample": sample.name,
            "draws": p.sha(sample),
        },
    )
    return y, m


def main(scope, follow, workers):
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert p.read(p.WORK / "coco/sources.json") == se.lock()
    pending = [k for k in pairs(scope) if not record(*k).is_file()]
    jobs = set()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        while pending:
            ready = [k for k in pending if dest(*k).is_file()]
            for key in ready:
                jobs.add(pool.submit(evaluate, *key))
                pending.remove(key)
            for job in list(jobs):
                if job.done():
                    print("Paired", *job.result(), flush=True)
                    jobs.remove(job)
            if pending:
                if not follow:
                    raise FileNotFoundError(pending)
                state = p.read(p.WORK / "jobs" / ("pose-" + scope) / "status.json")[
                    "state"
                ]
                if state in ("complete", "failed") and not any(
                    dest(*k).is_file() for k in pending
                ):
                    raise RuntimeError(state, pending)
                sleep(3)
        for job in as_completed(jobs):
            print("Paired", *job.result(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", choices=p.SCOPES)
    cli.add_argument("--follow", action="store_true")
    cli.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    args = cli.parse_args()
    main(args.scope, args.follow, args.workers)
