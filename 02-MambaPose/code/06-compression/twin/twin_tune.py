"""Tune unconstrained half-group scales or tie the gradients of each shared pair."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from region_layout import read

from . import m04_qat
from .data import digest
from .m04_data import fit_crops, prepare, receipt
from .m04_local import teacher
from .twin_codec import HEAD, TWIN, unpack_pair
from .twin_data import ROOT, TUNES, TwinBank, decoding, labels, model
from .twin_fit import verified
from .twin_snap import check
from .two_data import ZONES, trained

SHARED = {"tx": ("xplain", "shared"), "ty": ("yplain", "reshared")}
BATCHES = {"free": ("ts", "th"), "tied": ("tx", "ty")}


def is_twin(fields):
    return "codec" in fields and int(fields["codec"][0]) == TWIN


def expanded(bank, p):
    bare = SHARED[p][0]
    parent = labels()[TUNES[p]].split("_")[0]
    fields = bank.data(parent)
    data = {k: unpack_pair(v) if is_twin(v) else v for k, v in fields.items()}
    recipe = {"paired": parent, "pairs_sha256": bank.hashes[parent], "tied": True}
    if not (bank.store / bare).exists():
        bank.save(bare, 2, data, recipe, {}, regions=list(ZONES))
    if bank.info(bare)["recipe"] != recipe:
        raise ValueError("Changed shared initialization")
    return model(bare)


class Shared(m04_qat.Student):
    """Learn one displacement for each half of each table row, even across directions."""

    def __init__(self, bank, net, key, temporal):
        super().__init__(bank, net, key, temporal)
        source = bank.info(key.split("_")[0])["recipe"]["paired"]
        parent = bank.data(source)
        lookup = defaultdict(list)
        for name, (k, _, _, off) in self.parts.items():
            lookup[k].append((self.parts, name, off))
        for name, off in self.teacher_site.off.items():
            k = self.teacher_site.groups[name][0]
            lookup[k].append((self.teacher_site.off, name, off))
        for path in self.paths.values():
            for suffix, layers in path.eligible.items():
                k = bank.names[path.site + suffix]
                for op in layers:
                    lookup[k].append((path.offset, op, path.offset[op]))
        keys = {k for k, z in bank.matrices.items() if z in ZONES}
        slots = [id(o) for entries in lookup.values() for _, _, o in entries]
        if set(lookup) != keys or sorted(slots) != sorted(map(id, self.params)):
            raise ValueError("Not all trainable sites assigned exactly once")
        self.params = []
        self.bindings = []
        for k, entries in lookup.items():
            if not is_twin(parent[k]):
                self.params.extend(o for _, _, o in entries)
                continue
            data = parent[k]["mult"]
            ids = (data[HEAD:].view(np.uint8) & 63).astype(np.int64)
            if not np.array_equal(
                data[:HEAD].reshape(64, 2)[ids].flatten(), self.fields[k]["mult"]
            ):
                raise ValueError("Initial assignment changed")
            parameter = torch.nn.Parameter(torch.zeros((64, 2), device="cuda"))
            self.params.append(parameter)
            used = 0
            for mapping, name, off in entries:
                count = off.numel() // 2
                select = torch.from_numpy(ids[used : used + count]).cuda()
                self.bindings.append((mapping, name, off.shape, parameter, select))
                used += count
            if used != len(ids):
                raise ValueError("Directional cut bisects a group")
        print("Optimization variables", sum(p.numel() for p in self.params), flush=True)

    def forward(self, *args, **kwargs):
        for mapping, name, shape, parameter, ids in self.bindings:
            offset = parameter[ids].view(shape)
            mapping[name] = (
                (*mapping[name][:3], offset) if mapping is self.parts else offset
            )
        return super().forward(*args, **kwargs)


def compress_tied(bank, p):
    before = labels()[TUNES[p]].split("_")[0]
    original = bank.data(before)
    after = bank.components(trained(p))
    method = labels()[SHARED[p][1]].split("_")[0]
    final = {}
    report = {}
    for k, row in original.items():
        learned = after[k]
        if not is_twin(row):
            final[k] = learned
            continue
        table = row["mult"][:HEAD].copy().reshape(64, 2)
        word = row["mult"][HEAD:]
        ids = word.view(np.uint8) & 63
        gains = learned["mult"].reshape(-1, 2)
        unique, first = np.unique(ids, return_index=True)
        table[unique] = gains[first]
        final[k] = dict(row, mult=np.r_[table.flatten(), word])
        results = unpack_pair(final[k])
        if results.keys() != learned.keys() or any(
            not np.array_equal(v, learned[f]) for f, v in results.items()
        ):
            raise ValueError(("Shared multipliers diverged", k))
        report[k] = {
            "assigned": len(unique),
            "changed": int((table.ravel() != row["mult"][:HEAD]).sum()),
        }
    recipe = {
        "parent": before,
        "training": trained(p),
        "source": bank.hashes[before],
        "gradient": "shared",
        "trained": {m: bank.info(m)["sha256"] for m in trained(p).split("_")[:3]},
    }
    if not (bank.store / method).exists():
        bank.save(method, 2, final, recipe, report, regions=list(ZONES))
    if bank.info(method)["recipe"] != recipe:
        raise ValueError("Changed shared tuning")
    return model(method)


def group_record(stage, bank):
    fields = {}
    for p in BATCHES[stage]:
        keys = trained(p).split("_")[:3]
        if p in SHARED:
            keys.extend((SHARED[p][0], labels()[SHARED[p][1]].split("_")[0]))
        fields[p] = {k: bank.info(k)["sha256"] for k in keys}
        for k in keys:
            bank.data(k)
    return {"code": digest(Path(__file__)), "hashes": fields}


def validate(stage, bank):
    if group_record(stage, bank) != read(ROOT / f"trained_{stage}.json"):
        raise ValueError("Changed multiplier tuning")


def main(stage):
    prepare()
    bank = TwinBank()
    verified(bank)
    if stage == "tied":
        for mode in ("half", "qh"):
            check(mode, bank)
    if (ROOT / f"trained_{stage}.json").exists():
        validate(stage, bank)
        return
    samples, info = fit_crops(2048, 1221, True)
    ref = teacher(bank, samples)
    pixels = torch.cat(samples).cuda()
    with decoding():
        for p in BATCHES[stage]:
            student = expanded(bank, p) if p in SHARED else labels()[TUNES[p]]
            cls = Shared if p in SHARED else m04_qat.Student
            with patch.object(m04_qat, "Student", cls):
                result = m04_qat.optimize(
                    bank, student, p, "v", 8, pixels, ref, info, 32
                )
            if result != trained(p):
                raise ValueError("Wrong student")
            if p in SHARED:
                result = compress_tied(bank, p)
            print("Calibrated", p, result, flush=True)
    receipt(ROOT / f"trained_{stage}.json", group_record(stage, bank))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=tuple(BATCHES))
    main(p.parse_args().stage)
