"""Extend the original W and C controls to three and seven bits without changing old artifacts."""

import argparse

import torch

from archive import setup_env
from region_fit import grid_options
from region_round import project, training_inputs
from weight_grid import encode_adaptive, span

from .data import study
from .grids import encode
from .storage import Bank, blocks, flatten


@torch.no_grad()
def main(tag):
    setup_env(tag)
    if (study(tag) / "locked.json").is_file():
        raise ValueError("Frozen")
    bank = Bank(tag)
    todo = [m for m in ("w3", "c3", "c7") if not (bank.store / m).exists()]
    if not todo:
        return
    fmt, named, observer, means, cal = training_inputs(tag, bank.origin)
    entries = {e["name"]: e for e in bank.entries.values()}
    if "w3" in todo:
        values = {}
        for k in bank.matrices:
            name = bank.entries[k]["name"]
            w = named[name].detach().float().contiguous()
            x = w.reshape(-1, span(w, name, tag))
            label, (q, m, shift, step), _ = next(
                grid_options(fmt, None, None, x, torch.ones_like(x), 3, 0)
            )
            if label != "w3":
                raise ValueError("Wrong source")
            values[k] = encode(q, m, shift, w, 3)
            if name in means:
                bias = name[:-6] + "bias"
                b = named[bias] + ((w - (q * step).view_as(w)) * means[name]).flatten(
                    1
                ).sum(1)
                data, _ = encode_adaptive(b, bias, tag, permit_tail=False)
                values[bank.names[bias]] = {
                    s: v for s, v in data.items() if s != "tail"
                }
        bank.save(
            "w3",
            3,
            values,
            {"calibration": cal, "format": "legacy UniformWeightSpec(3)"},
            {},
        )
        print("W3", len(values), flush=True)
    for key in [k for k in todo if k[0] == "c"]:
        base = "w" + key[1]
        orig = flatten(bank.data(base))
        target = dict(orig)
        rows = {}
        for k in bank.matrices:
            name = bank.entries[k]["name"]
            if name not in observer.data:
                continue
            h, g = observer.get(name, name in means)
            rows[name] = project(
                tag, name, named, means, entries, orig, target, h, g, int(key[1])
            )
        bank.save(
            key,
            int(key[1]),
            blocks(target),
            {"calibration": cal, "parent": base, "steps": 16, "ridge": 0.1},
            rows,
        )
        print(key, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    main(p.parse_args().tag)
