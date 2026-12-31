"""Source-paired AP differences on BBAT, reusing the exact detector output and COCO evaluator."""

import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from setup_study import BRANCHES, CASES, OUT, VIEWS, read, result, sha

# isort: split
import torch
from paired_s16 import Matches
from region_dev import checksum
from score_integer import rows_to_units
from study27 import baseball

DRAWS = 2000
SEED = 1229
NAMES = ("ball_AP", "bat_AP", "ball_F1", "bat_F1", "endpoints")


def target(name, view):
    return OUT / "resample" / f"{name}-{view}.npz"


def partitions():
    from metrics import batches, images_for
    from samples import group

    metadata = [
        [(g, r) for _, g, r in batch] for batch in batches(images_for("search-val"), 8)
    ]
    order = [r["image"] for batch in metadata for _, r in batch]
    assert len(set(order)) == len(order) == 600
    groups = defaultdict(list)
    for i, f in enumerate(order):
        groups[group(f)].append(i)
    assert len(groups) == 232
    rng = np.random.default_rng(SEED)
    blocks = list(groups.values())
    samples = [
        [i for g in rng.integers(0, len(blocks), size=len(blocks)) for i in blocks[g]]
        for _ in range(DRAWS)
    ]
    return metadata, checksum(order), samples


def restore_rows(name, view, metadata, ids):
    from metrics import rows_for

    output = result(name, view)
    record = read(output)
    pred = OUT / "predictions" / (output.stem + ".bin")
    assert sha(pred) == record["outputs"]["pose"]
    assert record["data"]["bbat_ids"] == ids
    bb = np.fromfile(pred, dtype="<i2").reshape((856, 300, 12))[:600]

    def batches():
        first = 0
        for meta in metadata:
            n = len(meta)
            yield (
                [rows_to_units(torch.from_numpy(bb[first : first + n]))],
                [None] * n,
                meta,
            )
            first += n
        assert first == 600

    return rows_for(lambda frames: frames, batches()), record


def replay(name, view, metadata, ids, samples):
    from metrics import ap
    from paired import fractions, measure

    start = time.monotonic()
    output = result(name, view)
    rows, record = restore_rows(name, view, metadata, ids)
    tally = np.array([measure(r, "joint", 0.275) for r in rows])
    scorers = [Matches(rows, f) for f in ("ball", "bat")]

    def scores(indices):
        rates = fractions(tally[indices].sum(0, keepdims=True), True)[0] * 100
        return np.array([sc(indices) for sc in scorers] + list(rates))

    point = scores(list(range(600)))
    truth = [record["metrics"][n] for n in NAMES]
    np.testing.assert_allclose(point, truth, rtol=0, atol=1e-7)
    draws = np.empty((DRAWS, len(NAMES)))
    for index, indices in enumerate(samples):
        draws[index] = scores(indices)
        if index == 0:
            for j, f in enumerate(("ball", "bat")):
                official = ap([rows[i] for i in indices], f)["AP50_95"] * 100
                assert abs(official - draws[0, j]) < 1e-7
    assert np.isfinite(draws).all()
    path = target(name, view)
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        file = Path(tmp) / "draws.npz"
        np.savez(
            file,
            point=point,
            draws=draws,
            seed=SEED,
            groups=232,
            record=sha(output),
            order=ids,
        )
        file.replace(path)
    print(
        name,
        view,
        "paired",
        DRAWS,
        "draws in",
        round(time.monotonic() - start, 1),
        "s",
        flush=True,
    )


def iou_report():
    """Resolve the original-image AP into the ten contributions used in the mean."""
    from metrics import ap
    from report_z import AUDIT, csv_out, title

    metadata, ids, _ = partitions()
    lines = []
    for name in [*CASES, *BRANCHES]:
        rows, record = restore_rows(name, "dev", metadata, ids)
        for field in ("ball", "bat"):
            scorer = Matches(rows, field)
            point = scorer(list(range(len(rows))))
            levels = np.arange(50, 96, 5)
            np.testing.assert_allclose(scorer.ev.params.iouThrs, levels / 100)
            p = np.asarray(scorer.ev.eval["precision"])
            assert p.shape == (10, 101, 1, 1, 1)
            by_iou = p[:, :, 0, 0, 0].mean(axis=1) * 100
            official = ap(rows, field)
            np.testing.assert_allclose(
                [point, by_iou.mean(), by_iou[0], by_iou[5]],
                [
                    record["metrics"][field + "_AP"],
                    official["AP50_95"] * 100,
                    official["AP50"] * 100,
                    official["AP75"] * 100,
                ],
                rtol=0,
                atol=1e-7,
            )
            lines.append(
                dict(
                    run=name,
                    model=title(name),
                    field=field,
                    AP=point,
                    **{
                        f"AP{level}": score
                        for level, score in zip(levels, by_iou, strict=True)
                    },
                )
            )
    csv_out(AUDIT / "iou.csv", lines)
    print(len(lines), "original-image APs checked at ten IoU thresholds")


def process():
    pairs = [
        (m, v)
        for v in VIEWS
        for m in [*CASES, *BRANCHES]
        if result(m, v).exists() and not target(m, v).exists()
    ]
    if not pairs:
        return
    with baseball.locations(), torch.inference_mode():
        data = partitions()
        for m, v in pairs:
            replay(m, v, *data)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["iou"]:
        with baseball.locations(), torch.inference_mode():
            iou_report()
    elif not sys.argv[1:]:
        process()
    else:
        raise SystemExit("Choose iou or run without arguments")
