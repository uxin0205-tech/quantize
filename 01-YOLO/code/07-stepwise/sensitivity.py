"""BBAT repeated-pixel sensitivity. Keep every official score and the original winners."""

import gc
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from final06.protocol import BASE, read, sha, write
from final06.s16_study import reduced
from region_dev import collate
from score_integer import rows_to_units
from study27.baseball import locations

from .calibration import LocalBank
from .design import ALPHA, OUT, VIEWS, decision, physical
from .plan import frozen
from .screen import SharedFeatures
from .splits import pixels

DIR = OUT / "sensitivity"


def inventory():
    from metrics import images_for

    output = {}
    for label, expected in (("search-val", 588), ("formal-val", 670)):
        images = defaultdict(list)
        for image, truth, _ in images_for(label):
            images[pixels(image)].append((image.name, sha(truth)))
        repeats = [rows for rows in images.values() if len(rows) > 1]
        if len(images) != expected or any(
            len({r[1] for r in dup}) != 1 or len(dup) != 2 for dup in repeats
        ):
            raise ValueError(("Check duplicate labels", label))
        output[label] = [
            {"keep": dup[0][0], "skip": dup[1][0], "annotation": dup[0][1]}
            for dup in repeats
        ]
    write(DIR / "duplicates.json", output)
    return output


def unique(rows, label):
    pairs = read(DIR / "duplicates.json")[label]
    all_names = {x["image"] for x in rows}
    if len(all_names) != len(rows) or any(
        r[f] not in all_names for r in pairs for f in ("keep", "skip")
    ):
        raise ValueError("Different BBAT input")
    remove = {r["skip"] for r in pairs}
    return [x for x in rows if x["image"] not in remove]


def score(rows):
    from metrics import ap, ball, bat
    from screen import ordered

    pts = ordered(rows)
    return {
        "ball_AP": 100 * ap(rows, "ball")["AP50_95"],
        "ball_F1": 100 * ball(rows, 0.275)["f1"],
        "bat_AP": 100 * ap(rows, "bat")["AP50_95"],
        "bat_F1": 100 * bat(rows)["f1"],
        "endpoints": 100 * pts["point10"] / pts["visible"],
    }


@contextmanager
def formal(tag):
    """Collect the same predictions from the normal sports evaluator, without an extra forward pass."""
    import metrics

    original = metrics.rows_for
    reduced_rows = []

    def observe(*args, **kwargs):
        rows = original(*args, **kwargs)
        if len(rows) == 683:
            reduced_rows.extend(unique(rows, "formal-val"))
        return rows

    with patch.object(metrics, "rows_for", observe):
        yield
    if len(reduced_rows) != 670:
        raise ValueError("Incomplete deduplicated formal set")
    result = score(reduced_rows)
    write(
        DIR / "formal" / (tag + ".json"),
        {
            "sports": sha(OUT / "baseball" / (tag + ".json")),
            "pairs": sha(DIR / "duplicates.json"),
            "n": len(reduced_rows),
            "metrics": result,
        },
    )


def shortlist(steps):
    comparisons = []
    for track, seq in steps.items():
        for i, s in enumerate(seq):
            if i == 2:
                continue
            table = s["ranking"]
            comparisons.append((track, i, "top", table[:2]))
            if track == "free":
                same = [r for r in table if r["bits"] == 4]
                # The original top two plus T4 if outside that pair.
                comparisons.append(
                    (
                        track,
                        i,
                        "w4",
                        [r for r in same if r in same[:2] or r["method"] == "t4"],
                    )
                )
    return comparisons


def measure(key, v, engine, bank, batches, reuse):
    from metrics import rows_for

    f = DIR / v / (key + ".json")
    src = OUT / v / f.name
    row = read(src)
    if not f.is_file():
        with TemporaryDirectory(dir=DIR) as temp:
            net, _, meta = reduced(bank, physical(key), Path(temp))
            if row["one_class"] != meta:
                raise ValueError("Not the same weights")
            engine.attach(net, tuple(physical(key).split("_")[:2]), reuse)

            def outputs():
                for x, meta in batches:
                    values = rows_to_units(engine(x, tasks=("pose",))["pose"])
                    yield [values], [None] * len(meta), meta

            rows = rows_for(lambda x: x, outputs())
            del net.head
            engine.net = None
            del net
            ref = score(rows)
            if len(rows) != 600 or any(
                abs(row["metrics"][m] - y) > 1e-7 for m, y in ref.items()
            ):
                raise ValueError(("Could not reproduce original BBAT scores", key, v))
            subset = unique(rows, "search-val")
            if len(subset) != 588:
                raise ValueError("Different repeated items")
            result = dict(row["metrics"], **score(subset))
            write(
                f,
                {
                    "source": sha(src),
                    "pairs": sha(DIR / "duplicates.json"),
                    "metrics": result,
                },
            )
            print("BBAT subset", v, key, flush=True)
    saved = read(f)
    if saved["source"] != sha(src) or saved["pairs"] != sha(DIR / "duplicates.json"):
        raise ValueError("Changed scoring inputs")
    return saved["metrics"]


@torch.inference_mode()
def main():
    from metrics import images_for

    inventory()
    cases = shortlist(frozen())
    bank = LocalBank()
    batches = list(collate(images_for("search-val")))
    results = []
    for track, i, kind, table in cases:
        rows = [
            {
                "method": r["method"],
                "key": r["key"],
                "original": r["score"],
                "raw": r["model_bytes"],
            }
            for r in table
        ]
        for v in VIEWS:
            engine = SharedFeatures(v == "mirror")
            ref = measure(BASE, v, engine, bank, batches, False)
            for row in rows:
                vals = measure(row["key"], v, engine, bank, batches, i == 3)
                row[v] = decision(vals, i, ref)
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        for row in rows:
            row["score"] = ALPHA * row["dev"] + (1 - ALPHA) * row["mirror"]
        best = min(rows, key=lambda r: (r["score"], r["raw"], r["method"]))
        results.append(
            {
                "track": track,
                "stage": i + 1,
                "kind": kind,
                "rows": rows,
                "original": rows[0]["method"],
                "subset": best["method"],
            }
        )
    write(
        DIR / "complete.json",
        {
            "locked": sha(OUT / "locked.json"),
            "pairs": sha(DIR / "duplicates.json"),
            "results": results,
        },
    )


if __name__ == "__main__":
    with locations():
        main()
