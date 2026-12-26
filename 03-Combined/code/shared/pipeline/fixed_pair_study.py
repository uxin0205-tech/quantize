"""A fixed 4 MB pair-format study with independent nomination, holdout and test sets."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import torch

from region_dev import Pose
from region_layout import read

from . import paired_stage
from .act_holdout import Holdout
from .data import digest
from .m04_data import prepare, receipt
from .twin_data import decoding


@dataclass(frozen=True)
class FixedPairStudy:
    data: ModuleType
    bank: type
    reference: type
    validate: Callable
    record: str
    split: str
    images: int
    excluded: int

    def records(self, split):
        return paired_stage.records(
            split,
            {**self.data.labels(), **self.data.CONTROLS},
            root=self.data.ROOT,
            source=self.data.source,
            count=self.images,
        )

    def nominate(self):
        bank = self.bank()
        for size in self.data.BATCHES:
            self.validate(bank, size)
        rows = self.records("dev")
        if any(v["saturations"] for v in rows.values()) or any(
            rows[k]["model_bytes"] != 3997584 for k in self.data.labels().values()
        ):
            raise ValueError("Different four-megabyte format or clipping")
        return {
            "cases": self.data.labels(),
            "controls": self.data.CONTROLS,
            "inputs": {
                f: digest(self.data.ROOT / (f + ".json"))
                for f in (self.record, "probe", *self.data.BATCHES)
            },
            "rows": {
                k: digest(self.data.source(k) / "dev" / (k + ".json")) for k in rows
            },
            "fixtures": {
                k: digest(self.data.source(k) / "packed" / k / "fixture.json")
                for k in rows
            },
            "logs": {
                p.parent.name + "/" + p.name: digest(p)
                for p in sorted((self.data.ROOT / "bank").glob("*/*.json"))
            },
        }

    def freeze(self):
        if self.nominate() != read(self.data.ROOT / "finalists.json"):
            raise ValueError("Changed calibration")
        rows = self.records("dev")
        hold = self.records("holdout")
        d = read(self.data.ROOT / "images.json")
        if (d["images"], d["excluded_fit"], d["overlap"], d["split"]) != (
            self.images,
            self.excluded,
            0,
            self.split,
        ) or any(
            hold[k]["payload_sha256"] != r["payload_sha256"]
            or hold[k]["data"]["crop_ids"] != d["crop_ids"]
            or hold[k]["saturations"]
            for k, r in rows.items()
        ):
            raise ValueError("Cohort, state or payload changed")
        return {
            "models": self.data.labels(),
            "records": rows,
            "formal_keys": list(self.data.labels().values()),
            "nomination": digest(self.data.ROOT / "finalists.json"),
            "images": digest(self.data.ROOT / "images.json"),
            "holdout": {
                k: digest(self.data.ROOT / "holdout" / (k + ".json")) for k in rows
            },
        }

    def verify(self):
        out = read(self.data.ROOT / "locked.json")
        if out != self.freeze():
            raise ValueError("Different candidates")
        return out

    @torch.inference_mode()
    def score(self, stage):
        if (self.data.ROOT / "locked.json").exists():
            raise ValueError("Scores already locked")
        bank = self.bank()
        prepare()
        if stage == "holdout":
            if self.nominate() != read(self.data.ROOT / "finalists.json"):
                raise ValueError("Missing candidates")
            todo = {**self.data.labels(), **self.data.CONTROLS}
            cohort = Holdout(self.split)
        else:
            if (self.data.ROOT / "finalists.json").exists():
                raise ValueError("Already nominated")
            for size in self.data.BATCHES if stage == "dev" else (stage,):
                self.validate(bank, size)
            todo = {
                k: v
                for k, v in self.data.labels().items()
                if stage == "dev" or k.endswith("_" + stage)
            }
            cohort = Pose()
        folder = "holdout" if stage == "holdout" else "dev"
        paired_stage.assess(
            bank,
            self.reference(bank),
            cohort,
            todo,
            folder,
            root=self.data.ROOT,
            source=self.data.source,
            count=self.images,
        )
        if stage == "dev":
            receipt(self.data.ROOT / "finalists.json", self.nominate())
        if stage == "holdout":
            receipt(self.data.ROOT / "locked.json", self.freeze())

    def main(self):
        p = argparse.ArgumentParser(description=self.split)
        p.add_argument(
            "stage", choices=(*self.data.BATCHES, "dev", "holdout", "formal", "verify")
        )
        p.add_argument("--batch", type=int, choices=range(1, 7), default=3)
        a = p.parse_args()
        with decoding():
            if a.stage == "formal":
                paired_stage.formal(
                    self.verify()["formal_keys"], a.batch, self.data.ROOT
                )
            elif a.stage == "verify":
                print(self.verify()["models"])
            else:
                self.score(a.stage)
