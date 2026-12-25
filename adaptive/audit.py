"""Audit the exact selected policy bytes, independent unpacking and integer GPU execution."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from archive import setup_env
from bitstorage import SD4_TAG, TABLE_TAG
from region_audit import verify
from region_layout import REGIONS, read

from .data import digest, study
from .storage import Bank, flatten, label


class Reference:
    """Interface to the original independent decoder with per-region codebook checks."""

    def __init__(self, bank):
        self.bank = bank
        self.tag = bank.tag
        self.zones = bank.owners
        self.counts = bank.counts
        self.values = {"w8": flatten(bank.data("w8"))}

    def arrays(self, policy):
        for z, m in policy.items():
            if z not in self.bank.info(m)["regions"]:
                raise ValueError("Undeclared region")
            if m not in self.values:
                self.values[m] = flatten(self.bank.data(m))
        return flatten(self.bank.components(label(self.tag, policy)))

    def expected_codec(self, method, zone, fields):
        info = self.bank.info(method)
        table = info.get("codebook", {}).get(zone)
        if isinstance(table, list):
            if "alphabet" not in fields or fields["alphabet"].tolist() != table:
                raise ValueError("Region codebook mismatch")
            return TABLE_TAG + info["bits"]
        if "alphabet" in fields:
            raise ValueError("Unexpected codebook")
        if method in ("sd4", "lssd4"):
            return SD4_TAG
        return info["bits"]


def freeze_one(bank, reference, key, record):
    root = bank.root
    row = read(root / "dev" / (key + ".json"))
    if key != row["key"] or record != row:
        raise ValueError("Changed development record")
    target = root / "packed" / key
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        with TemporaryDirectory(dir=target.parent) as tmp:
            dest = Path(tmp) / "model"
            meta = bank.export(key, dest)
            if any(row[k] != v for k, v in meta.items()):
                raise ValueError("Deployment model differs from the scored model")
            dest.rename(target)
    if (
        sum(f.stat().st_size for f in target.iterdir() if f.name != "fixture.json")
        != row["model_bytes"]
    ):
        raise ValueError("Model size mismatch")
    bank.verify_file(key, target)
    header = read(target / "index.json")
    if any(
        digest(target / name) != h
        for name, h in header.get("table_checksums", {}).items()
    ):
        raise ValueError("Lookup tables changed")
    verify(reference, {**row, "matrix_count": sum(bank.counts.values())}, target)


def main(tag):
    setup_env(tag)
    bank = Bank(tag)
    ref = Reference(bank)
    frozen = read(study(tag) / "locked.json")
    for key in frozen["formal_keys"]:
        freeze_one(bank, ref, key, frozen["records"][key])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    main(p.parse_args().tag)
