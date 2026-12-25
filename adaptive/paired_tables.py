"""Paired COCO resampling for studies with shared upstream controls."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

from .act_paired import contrast
from .dev import BASE
from .m04_data import receipt
from .m04_paired import DRAWS, SEED, N, bootstrap
from .two_study import result


def _read_case(k, source, root):
    # Bound verifiers can contain a module. Only the two paths and the policy
    # name are needed by a resampling worker.
    r = bootstrap(k, source)
    if source == root and abs(result(k, root=root)["scores"]["AP"] - r["point"]) > 1e-8:
        raise ValueError("Point AP changed")
    return r


@dataclass(frozen=True)
class PairedStudy:
    root: Path
    source: Callable
    verify: Callable
    pairs: Callable

    def get(self, k):
        """Return one cached comparison for the single-process report builders."""
        return _read_case(k, self.source(k), self.root)

    def compare(self, series, lock):
        if (
            set(series) != set(lock["records"])
            or len({d["membership"] for d in series.values()}) != 1
            or any(
                d["payload_sha256"] != lock["records"][k]["payload_sha256"]
                for k, d in series.items()
            )
        ):
            raise ValueError("Different model or membership")
        return {
            "images": N,
            "seed": SEED,
            "draws": DRAWS,
            "membership": series[BASE]["membership"],
            "points": {k: d["point"] for k, d in series.items()},
            "matches": {k: d["matches_sha256"] for k, d in series.items()},
            "differences": {
                label: {"candidate": a, "control": b, **contrast(series, [a], [b])}
                for label, (a, b) in self.pairs().items()
            },
        }

    def main(self, ready):
        lock = self.verify()
        keys = list(lock["records"])
        (self.root / "paired_draws").mkdir(exist_ok=True)
        if ready:
            keys = [
                k
                for k in keys
                if (self.source(k) / "formal" / k / "coco/scores.json").exists()
                and (
                    self.source(k) == self.root
                    or (self.source(k) / "paired_draws" / (k + ".json")).exists()
                )
            ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = pool.map(
                _read_case,
                keys,
                (self.source(k) for k in keys),
                repeat(self.root),
            )
            data = dict(zip(keys, rows, strict=True))
        if len(keys) == len(lock["records"]):
            receipt(self.root / "paired.json", self.compare(data, lock))
            print("Verified", len(self.pairs()), "paired AP contrasts")
        else:
            print("Cached", len(keys), "of", len(lock["records"]))
