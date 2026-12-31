"""Measure additional trunk prefixes and independently recombine the two YOLO heads."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from final06.protocol import BASE, read, sha, write
from study27.baseball import locations

from . import screen, trade
from .capacity import measure, package
from .design import COLUMNS, OUT, VIEWS, physical
from .plan import frozen

DIR = OUT / "budget"


def source(view, key):
    original = OUT / view / (key + ".json")
    return original if original.is_file() else DIR / view / original.name


def repeated(view, key):
    return DIR / "repeat" / view / (key + ".json")


def registration():
    steps = frozen()
    bank = screen.LocalBank()
    sizes = {r["key"]: measure(bank, r["key"]) for r in steps["free"][0]["ranking"]}
    layout = trade.candidates(steps, sizes)
    plan = dict(
        protocol=trade.criterion(),
        locked=sha(OUT / "locked.json"),
        rules=sha(Path(trade.__file__)),
        engine=sha(Path(__file__)),
        packing=sha(Path(__file__).with_name("capacity.py")),
        layout=layout,
    )
    write(DIR / "design.json", plan)
    return layout


class HostPyramid(dict):
    """Keep an exact copy of the three integer maps in RAM between head trials."""

    def __setitem__(self, pixels, levels):
        if any(x.dtype != torch.int32 for x in levels):
            raise ValueError("Unexpected pyramid format")
        super().__setitem__(pixels, tuple(f.cpu() for f in levels))

    def __getitem__(self, pixels):
        return tuple(f.to(pixels.device) for f in super().__getitem__(pixels))


class Cached(screen.SharedFeatures):
    def __init__(self, mirror):
        super().__init__(mirror)
        self.levels = HostPyramid()

    def attach(self, net, key, cache):
        super().attach(net, key, cache)
        free = next(
            (
                int(v.split()[1]) * 1024
                for v in Path("/proc/meminfo").read_text().splitlines()
                if v.startswith("MemAvailable:")
            ),
            0,
        )
        self.budget = max(0, min(14 << 30, free - (32 << 30)))


def observations(key, resolve=source):
    return {view: read(resolve(view, key))["metrics"] for view in VIEWS}


def price(bank, key):
    f = DIR / "qms" / (key + ".json")
    cache = OUT / "capacity" / f.name
    dev = OUT / "dev" / f.name
    if cache.exists() and dev.exists():
        row = read(cache)
        a = read(dev)
        if row["input"] != sha(dev) or row["payload"] != a["one_class"]["sha256"]:
            raise ValueError("Changed measured weight size")
        data = {k: v for k, v in row.items() if k != "input"}
        data.update(bank=a["bank_hashes"], source=a["payload_sha256"])
    elif f.is_file():
        data = read(f)
    else:
        data = package(bank, key)
    if data["key"] != key or data["bank"] != {
        k: bank.info(k)["sha256"] for k in physical(key).split("_")
    }:
        raise ValueError(("Different packages", key))
    if source("dev", key).is_file():
        r = read(source("dev", key))
        if (data["payload"], data["source"], data["raw"]) != (
            r["one_class"]["sha256"],
            r["payload_sha256"],
            r["one_class"]["model_bytes"],
        ):
            raise ValueError(("Different development and deployment weights", key))
    write(f, data)
    return data


def check_row(key, resolve=source):
    rows = [read(resolve(v, key)) for v in VIEWS]
    if rows[0]["one_class"] != rows[1]["one_class"] or any(
        row["experiment"] != key
        or row["view"] != v
        or row["data"] != read(source(v, BASE))["data"]
        or row["identity"] != read(OUT / "screen.json")
        for v, row in zip(VIEWS, rows, strict=True)
    ):
        raise ValueError(("Different measurements", key))
    return {v: sha(resolve(v, key)) for v in VIEWS}


def descriptor(key, entry, metrics, base):
    return {
        "key": key,
        "qms": entry["qms"],
        "bytes": entry["bytes"],
        **trade.evaluate(metrics, base),
    }


@torch.inference_mode()
def measure_prefixes():
    layout = registration()
    evaluation = screen.Screen()
    with patch.object(screen, "path", source):
        for view in VIEWS:
            engine = screen.SharedFeatures(view == "mirror")
            for key in layout["trunks"]:
                evaluation.measure(key, view, engine, False)
            del engine
            torch.cuda.empty_cache()
        base = observations(BASE)
        trunks = []
        for key in layout["trunks"]:
            check_row(key)
            entry = price(evaluation.bank, key)
            trunks.append(descriptor(key, entry, observations(key), base))
        axes = trade.axes(layout, trunks)
        write(
            DIR / "trunks.json",
            dict(protocol=sha(DIR / "design.json"), rows=trunks, **axes),
        )
        print("Trunk selection", axes["constraints"], flush=True)
        measured = set(layout["trunks"] + layout["routes"] + [BASE])
        for plan in axes["selected"]:
            measured.update(plan["pairs"])
            for v in VIEWS:
                engine = Cached(v == "mirror")
                for key in plan["pairs"]:
                    evaluation.measure(key, v, engine, True)
                del engine
                torch.cuda.empty_cache()
    raw = {key: check_row(key) for key in sorted(measured)}
    write(
        DIR / "axes.json",
        {
            "sources": raw,
            "trunks": sha(DIR / "trunks.json"),
            "paired": len(trade.sources(layout, axes)),
        },
    )
    print("Completed", len(raw), "development measurements", flush=True)


def controls():
    layout = registration()
    plan = read(DIR / "trunks.json")
    axes = read(DIR / "axes.json")
    if axes["trunks"] != sha(DIR / "trunks.json") or plan["protocol"] != sha(
        DIR / "design.json"
    ):
        raise ValueError("Changed prefix selection")
    data = {}
    for key, sig in axes["sources"].items():
        if sig != check_row(key):
            raise ValueError(("Changed head measurements", key))
        data[key] = observations(key)
    for v in VIEWS:
        known = {}
        for key, metrics in data.items():
            a, b, p, q = key.split("_")
            for k in COLUMNS:
                token = (a, b, p if k == "person_AP" else q, k)
                x = metrics[v][k]
                if known.setdefault(token, x) != x:
                    raise ValueError(("The branches are not independent", v, key, k))
    return trade.sources(layout, plan), data


def prices():
    os.nice(12)
    pairs, data = controls()
    bank = screen.LocalBank()
    full = price(bank, BASE)["bytes"]
    rows = []
    for key, (person, sport) in pairs.items():
        mix = trade.combine(data[person], data[sport])
        entry = price(bank, key)
        row = descriptor(key, entry, mix, data[BASE])
        rows.append({**row, "inputs": [person, sport]})
        if len(rows) % 20 == 0:
            print("Measured complete QMS", len(rows), "/", len(pairs), flush=True)
    write(
        DIR / "grid.json",
        dict(
            axes=sha(DIR / "axes.json"),
            w8=full,
            rows=rows,
            front=trade.frontier(rows),
            offers=trade.select(rows, full),
        ),
    )
    print("Offering", read(DIR / "grid.json")["offers"], flush=True)


@torch.inference_mode()
def confirm():
    pairs, data = controls()
    grid = read(DIR / "grid.json")
    if (
        grid["axes"] != sha(DIR / "axes.json")
        or trade.select(grid["rows"], grid["w8"]) != grid["offers"]
    ):
        raise ValueError("Changed budget candidates")
    engine = screen.Screen()
    picks = sorted({p["key"] for p in grid["offers"] if p["key"]})
    chosen = {}
    for key in picks:
        with patch.object(screen, "path", repeated):
            # Deliberately use the unmodified network, with no cached levels.
            for v in VIEWS:
                replay = screen.SharedFeatures(v == "mirror")
                r = engine.measure(key, v, replay, False)
                del replay
                torch.cuda.empty_cache()
        person, sport = pairs[key]
        combined = trade.combine(data[person], data[sport])
        entry = price(engine.bank, key)
        if (
            observations(key, repeated) != combined
            or entry["payload"] != r["one_class"]["sha256"]
            or entry["source"] != r["payload_sha256"]
        ):
            raise ValueError(("Prefix/head combination failed independent replay", key))
        chosen[key] = dict(replay=check_row(key, repeated), package=entry)
    write(DIR / "complete.json", dict(grid=sha(DIR / "grid.json"), chosen=chosen))
    print("Verified full reruns for", picks, flush=True)


if __name__ == "__main__":
    with locations():
        {"axes": measure_prefixes, "prices": prices, "confirm": confirm}[sys.argv[1]]()
