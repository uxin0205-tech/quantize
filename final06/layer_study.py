"""Measure one change at a time, then train only the two leading M04 regions."""

import sys
from unittest.mock import patch

import torch

from adaptive import m04_qat
from adaptive.m04_data import fit_crops, prepare
from adaptive.m04_local import teacher
from adaptive.storage import Bank

from .competition import objective
from .layer_plan import BITS, CONTROLS, LAYERS, START, STUDY, ZONES
from .m04_study import CONTROL, method, order, score
from .protocol import BASE, check, read, sha, write

PREFIX = {"backbone": "lba", "ss2d": "lss", "transformer": "ltr", "pair": "lpa"}


def bank_for(keys):
    LAYERS.mkdir(exist_ok=True, parents=True)
    bank = Bank("m04")
    for k in dict.fromkeys([BASE, CONTROL, START, *keys]):
        bank.components(k)
    bank.store = STUDY / "bank"
    bank.components(method("vector"))
    bank.root = LAYERS
    bank.store = LAYERS / "bank"
    bank.store.mkdir(exist_ok=True)
    return bank


def summary(rows):
    return {
        k: {
            "AP": r["metrics"]["AP"],
            "bytes": r["model_bytes"],
            "payload": r["payload_sha256"],
            "ids": r["data"]["crop_ids"],
        }
        for k, r in rows.items()
    }


def bit_test():
    keys = list(dict.fromkeys(k for _, k in [*BITS.values(), *CONTROLS.values()]))
    bank = bank_for(keys)
    # Every single comparison differs from START in exactly the advertised region.
    for i, zone in enumerate((*ZONES, "head7", "head4")):
        changed = [
            j
            for j, (a, b) in enumerate(
                zip(START.split("_"), BITS[zone][1].split("_"), strict=True)
            )
            if a != b
        ]
        if changed != [min(i, 3)]:
            raise ValueError((zone, changed))
    rows = score(bank, keys)
    for k in [START, "t4_t4_t4_w8"]:
        if summary({k: rows[k]}) != summary({k: read(STUDY / "dev" / (k + ".json"))}):
            raise ValueError("Mismatch with frozen development control")
    write(LAYERS / "bits.json", summary(rows))


def student_class(active):
    class Selected(m04_qat.Student):
        def __init__(self, bank, net, key, temporal):
            super().__init__(bank, net, key, temporal)
            groups = {z: [] for z in ZONES}
            groups["transformer"].extend(self.teacher_site.off.values())
            for path in self.paths.values():
                groups["ss2d"].extend(path.offset.values())
            for k, _, _, offset in self.parts.values():
                groups[bank.matrices[k]].append(offset)
            full = {id(p) for p in self.params}
            grouped = [id(p) for group in groups.values() for p in group]
            if (
                set(grouped) != full
                or len(grouped) != len(full)
                or set(active) - set(groups)
            ):
                raise ValueError("Unaccounted trainable parameter")
            selected = {id(p) for z in active for p in groups[z]}
            for p in self.params:
                if id(p) not in selected:
                    p.requires_grad_(False)
            self.params = [p for p in self.params if id(p) in selected]
            if not self.params:
                raise ValueError(active)

        def save(self, key, methods, recipe, detail, images):
            return super().save(
                key,
                methods,
                {**recipe, "trainable_regions": list(active)},
                detail,
                images,
            )

    return Selected


def locked_pair():
    rows = {z: read(LAYERS / (z + ".json")) for z in ZONES}
    rank = sorted(rows, key=lambda z: (-rows[z]["AP"], z))
    choice = {
        "single_region_AP": {z: rows[z]["AP"] for z in ZONES},
        "regions": rank[:2],
    }
    write(LAYERS / "pair_choice.json", choice)
    return rank[:2]


def train(label):
    start = read(STUDY / "start.json")
    if start["start"] != START:
        raise ValueError("Changed QAT parent")
    active = [label] if label in ZONES else locked_pair()
    bank = bank_for([])
    pixels, info = fit_crops(start["n"], start["seed"], True)
    if info["input_sha256"] != read(STUDY / "training/vector.json")["input"]:
        raise ValueError("Training crops differ")
    ref = teacher(bank, pixels)
    with (
        patch.object(m04_qat, "Student", student_class(active)),
        patch.object(m04_qat, "loss", objective("vector")),
    ):
        key = m04_qat.optimize(
            bank,
            START,
            PREFIX[label],
            "v",
            start["epochs"],
            torch.cat(pixels).cuda(),
            ref,
            info,
            start["batch"],
        )
    del ref, pixels
    torch.cuda.empty_cache()
    stats = {}
    for z, m in zip(ZONES, key.split("_")[:3], strict=True):
        if bank.info(m)["recipe"]["trainable_regions"] != active:
            raise ValueError("Wrong training mask")
        diag = read(bank.store / m / "diagnostics.json")
        if (diag["optimizer_steps"], diag["fit"], diag["check"]) != (392, 1558, 490):
            raise ValueError("Inconsistent training budget")
        if z not in active and diag["changed"]:
            raise ValueError(("Frozen weights moved", z, diag["changed"]))
        stats[z] = {k: diag[k] for k in ("changed", "eligible", "retained")}
    row = score(bank, [key])[key]
    base = read(STUDY / "dev" / (START + ".json"))
    if row["data"] != base["data"]:
        raise ValueError("Development split changed")
    write(
        LAYERS / (label + ".json"),
        {
            "key": key,
            "active": active,
            "AP": row["metrics"]["AP"],
            "stats": stats,
            "input": info["input_sha256"],
            "training_steps": 392,
            "payload": row["payload_sha256"],
        },
    )


def decide():
    singles = {z: read(LAYERS / (z + ".json"))["key"] for z in [*ZONES, "pair"]}
    tracks = {
        "parent": START,
        **singles,
        "vector": method("vector"),
        "previous": CONTROL,
    }
    bits = list(read(LAYERS / "bits.json"))
    bank = bank_for(bits)
    dev = score(bank, [*tracks.values(), *bits])
    chosen = min(tracks, key=lambda k: order(dev[tracks[k]]))
    write(
        LAYERS / "locked.json",
        {"tracks": tracks, "choice": chosen, "dev": summary(dev)},
    )
    hold = score(bank, [*tracks.values(), *bits], "confirmation")
    for k in [START, CONTROL, method("vector")]:
        old = read(STUDY / "confirmation" / (k + ".json"))
        if summary({k: old}) != summary({k: hold[k]}):
            raise ValueError("Wrong confirmation control")
    write(
        LAYERS / "comparison.json",
        {"lock": sha(LAYERS / "locked.json"), "confirmation": summary(hold)},
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    check()
    prepare()
    if mode == "bits":
        bit_test()
    elif mode == "decide":
        decide()
    elif mode in PREFIX:
        train(mode)
    else:
        raise ValueError(mode)
