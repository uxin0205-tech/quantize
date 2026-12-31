"""Supplementary 2 × 2 experiment, conditioned on the already frozen YOLO choices.

Compare a signed ternary or a four-entry learned alphabet with the same input
statistics, with or without cross-group compensation. Never change a winner.
"""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from adaptive import full, grids
from adaptive.feedback import refine
from bitstorage import decode_groups
from final06.protocol import BASE, read, sha, write
from study27 import baseball, calibrate
from weight_grid import span

from . import screen
from .calibration import LocalBank, model_and_stats, pending, put
from .design import ALPHA, COLUMNS, OUT, SEED, VIEWS, Z, alias, decision, replace
from .plan import frozen

DIR = OUT / "matched"
START = {"trif": "aware", "t2": "quad"}
CELLS = ("aware", "quad", "trif", "t2")


def register():
    plan = {
        "parent": sha(OUT / "locked.json"),
        "program": sha(Path(__file__)),
        "design": sha(OUT / "design.json"),
        "sources": START,
        "alpha": 0.5,
        "bits": 2,
        "contexts": ["step", "final"],
        "cells": CELLS,
        "rule": "Supplemental comparisons only. Do not rerank the main experiment.",
    }
    write(DIR / "plan.json", plan)
    return sha(DIR / "plan.json")


@torch.no_grad()
def calibrate_pairs(bank, identity):
    todo = pending(bank, START, identity)
    if not todo:
        return
    model, stats = model_and_stats(bank)
    named = dict(model.named_parameters())
    with calibrate.isolated("correct"):
        items, proof = full.inputs_manifest(128, SEED)
    if proof["image_digest"] != stats.report["input_hash"]:
        raise ValueError("Calibration set changed")
    raw = full.collect(model, bank, items, SEED)
    store, diag = defaultdict(dict), defaultdict(dict)
    for i, key in enumerate(bank.matrices):
        name = bank.entries[key]["name"]
        w = named[name].detach().float().contiguous()
        views, g = stats.gather(key)
        block = raw.pop(name)
        if block[2] != 18432 or block[3] != g:
            raise ValueError("Different sample count")
        d = span(w, name, "s16")
        center = name[:-6] + "bias" in named
        H, mu = full.profile(block, 0.5, center, d)
        full.consistency(H, mu, views, d, 0.5, center)
        for m in todo:
            fields = bank.data(alias(START[m]))[key]
            book = fields.get("alphabet")
            # Plain signed W2 also permits -2 at the bit level. Restrict the
            # optimizer to three distinct levels. Encode zero only as binary 00.
            levels = np.array([-1, 0, 0, 1], dtype=np.int8) if m == "trif" else book
            if (book is None) != (m == "trif"):
                raise ValueError("Wrong alphabet")
            q0, s0, shift = grids.decode(fields, w)
            q, mult, step, expo, info = refine(w, q0, s0, shift, H, 2, levels)
            data = grids.encode(q, mult, expo, w, 2, book)
            decoded = decode_groups(data, w.numel())["grid"]
            if (
                not np.array_equal(decoded.reshape(-1), q.cpu().numpy().reshape(-1))
                or (m == "trif" and not np.isin(decoded, [-1, 0, 1]).all())
                or any(data[k].nbytes != v.nbytes for k, v in fields.items())
                or info["final"] > info["initial"] + 1e-7
            ):
                raise ValueError(("Unmatched control", m, name))
            put(
                bank,
                named,
                key,
                name,
                m,
                data,
                (q * step).view_as(w),
                mu,
                g,
                store,
                diag,
                info,
            )
        if i % 20 == 0:
            print("2-bit calibration", i + 1, "of", len(bank.matrices), flush=True)
    for m in todo:
        bank.save(
            alias(m),
            2,
            store[m],
            {"method": m, "parent": START[m], "seed": SEED, "protocol": identity},
            diag[m],
            list(Z),
        )


def file(view, key):
    f = OUT / view / (key + ".json")
    return f if f.is_file() else DIR / view / (key + ".json")


@torch.inference_mode()
def main():
    seq = frozen()["free"]
    final = seq[-1]["winner"]
    identity = register()
    bank = LocalBank()
    calibrate_pairs(bank, identity)
    torch.cuda.empty_cache()
    index = {m: {"digest": bank.info(alias(m))["sha256"]} for m in START}
    write(DIR / "index.json", {"protocol": identity, "models": index})
    scorer = screen.Screen()
    scorer.index.update(index)
    rows = []
    for context in ("step", "final"):
        for i, step in enumerate(seq):
            start = step["start"] if context == "step" else final
            choices = {m: replace(start, i, m) for m in CELLS}
            results = {m: {} for m in CELLS}
            for v in VIEWS:
                engine = screen.SharedFeatures(v == "mirror")
                base = read(file(v, BASE))["metrics"]
                other = read(file(v, start))["metrics"]
                for m, key in choices.items():
                    with patch.object(screen, "path", file):
                        event = scorer.measure(key, v, engine, i >= 2)
                    if i >= 2 and any(
                        event["metrics"][k] != other[k]
                        for k in COLUMNS
                        if (k == "person_AP") == (i == 3)
                    ):
                        raise ValueError("Inactive arm changed")
                    results[m][v] = decision(event["metrics"], i, base)
                del engine
                torch.cuda.empty_cache()
            for m, key in choices.items():
                dev = read(file("dev", key))
                if dev["one_class"] != read(file("mirror", key))["one_class"]:
                    raise ValueError("Changed weights across views")
                # The matrix fields are checked in calibrate_pairs. The outer
                # archive also includes bias coding and variable-length metadata.
                a = results[m]
                rows.append(
                    dict(
                        context=context,
                        stage=i + 1,
                        zone=Z[i],
                        method=m,
                        key=key,
                        start=start,
                        bits=2,
                        **a,
                        score=ALPHA * a["dev"] + (1 - ALPHA) * a["mirror"],
                        raw={v: sha(file(v, key)) for v in VIEWS},
                    )
                )
    write(
        DIR / "complete.json",
        {"protocol": identity, "index": sha(DIR / "index.json"), "rows": rows},
    )
    print("verified", len(rows), "matched cases", flush=True)


if __name__ == "__main__":
    with baseball.locations():
        main()
