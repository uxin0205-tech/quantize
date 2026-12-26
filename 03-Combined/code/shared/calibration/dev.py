"""Measure real integer deployment graphs. Only development partitions are available here."""

import argparse
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from archive import setup_env
from infer import network
from region_layout import REGIONS, home, read, write

from .data import CrossDomain, study
from .storage import Bank, policy

BASE = "w8_w8_w8_w8"


def ledger(tag, folder="dev"):
    return {p.stem: read(p) for p in sorted((study(tag) / folder).glob("*.json"))}


def utility(ref, result):
    delta = [ref[k] - result[k] for k in ref]
    return sum(max(0, x) for x in delta) / len(delta) + 0.35 * max(0, *delta)


def check_prior(tag, key, row):
    prior = home(tag) / "dev" / (key + ".json")
    if prior.exists():
        old = read(prior)
        if old["model_bytes"] != row["model_bytes"] or any(
            abs(v - row["metrics"][k]) > 1e-7 for k, v in old["metrics"].items()
        ):
            raise ValueError(
                ("Old baseline not reproduced", key, old["metrics"], row["metrics"])
            )


class Session:
    def __init__(self, tag):
        self.tag = tag
        setup_env(tag)
        self.bank = Bank(tag)
        self.data = None
        self.split = None

    @torch.inference_mode()
    def run(self, cases, folder="dev", cache=False):
        tag = self.tag
        root = study(tag)
        if (root / "locked.json").exists():
            raise ValueError("Selection already locked")
        if folder not in ("dev", "mirror" if tag == "s16" else "confirmation"):
            raise ValueError("Unexpected development view")
        if cache and tag != "s16":
            raise ValueError("Feature reuse supports only S16")
        out = root / folder
        out.mkdir(exist_ok=True, parents=True)
        cases = list(dict.fromkeys([BASE, *cases]))
        missing = [k for k in cases if not (out / (k + ".json")).is_file()]
        if not missing:
            return
        split = "confirmation" if folder == "confirmation" else "dev"
        if self.data is None or self.split != split:
            self.split = split
            torch.manual_seed(1220)
            if tag == "s16":
                self.data = CrossDomain()
            elif split == "confirmation":
                from .m04_data import Confirmation

                self.data = Confirmation()
            else:
                from region_dev import Pose

                self.data = Pose()
            print(tag, "development", self.data.data, flush=True)
        ref = None
        count = 0
        uses = Counter(tuple(k.split("_")[:2]) for k in missing)
        memo = Features(folder == "mirror")
        for key in cases:
            cfg = policy(tag, key)
            file = out / (key + ".json")
            if file.exists():
                row = read(file)
                if row["data"] != self.data.data or row["bank_hashes"] != {
                    m: self.bank.info(m)["sha256"] for m in set(cfg.values())
                }:
                    raise ValueError("Changed dev data or weights")
                if key == BASE:
                    ref = row["metrics"]
                continue
            start = time.monotonic()
            with TemporaryDirectory(dir=root) as temp:
                tmp = Path(temp)
                record = self.bank.export(key, tmp / "model")
                name, net = network(tmp / "model")
                if name != tag or net.unused:
                    raise ValueError("Unexpected network")
                if tag == "s16" and (cache or folder == "mirror"):
                    trunk = tuple(key.split("_")[:2])
                    memo.attach(net, trunk, cache and uses[trunk] > 1)
                    result = self.data.score(memo, tmp)
                    memo.net = None
                else:
                    result = self.data.score(net, tmp)
                if (
                    tag == "m04"
                    and sum(c[1] for c in result["scans"])
                    != self.data.data["crops"] * 847872
                ):
                    raise ValueError("Incomplete SS2D")
                count += 1
                if key == BASE:
                    ref = result["metrics"]
                record.update(
                    result,
                    data=self.data.data,
                    loss=utility(ref, result["metrics"]),
                    seconds=time.monotonic() - start,
                )
                if folder == "dev":
                    check_prior(tag, key, record)
                else:
                    record["view"] = folder
                write(tmp / "score.json", record)
                os.link(tmp / "score.json", file)
                print(
                    f"{count}/{len(missing)}",
                    key,
                    record["model_bytes"],
                    round(record["loss"], 4),
                    *[round(v, 3) for v in result["metrics"].values()],
                    result.get("saturations", ""),
                    flush=True,
                )
                del net


class Features:
    """Reuse exact integer features only for identical trunk banks and input objects."""

    def __init__(self, mirror):
        self.mirror = mirror
        self.key = None
        self.levels = {}
        self.used = 0

    def attach(self, net, key, cache):
        if self.key != key:
            self.levels.clear()
            self.used = 0
        self.net, self.key = net, key
        self.cache = cache

    def __call__(self, pixels, tasks):
        if pixels in self.levels:
            levels = self.levels[pixels]
        else:
            levels = self.net.trunk(pixels.flip(3) if self.mirror else pixels)
            if self.cache:
                size = sum(z.nbytes for z in levels)
                if not self.used:
                    self.budget = max(
                        0,
                        torch.cuda.mem_get_info()[0]
                        + torch.cuda.memory_reserved()
                        - torch.cuda.memory_allocated()
                        - 5 * (1 << 30),
                    )
                if self.used + size <= self.budget:
                    self.levels[pixels] = levels
                    self.used += size
        result = {name: self.net.head(levels, name) for name in tasks}
        if self.mirror:
            for name, y in result.items():
                invert(y, pixels.shape[-1], name == "pose")
        return result


def invert(y, width, pose):
    """Restore Q4 xyxy and ordered bat endpoints without swapping identities."""
    if y.dtype != torch.int16 or y.shape[-1] != (12 if pose else 6):
        raise ValueError("Expected integer S16 output")
    dst = [0, 2, 6, 9] if pose else [0, 2]
    src = [2, 0, 6, 9] if pose else [2, 0]
    y[..., dst] = (16 * width - y[..., src].int()).clamp(-32768, 32767).short()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    p.add_argument("keys", nargs="*")
    p.add_argument("--cache", action="store_true")
    p.add_argument("--mirror", action="store_true")
    a = p.parse_args()
    Session(a.tag).run(a.keys, "mirror" if a.mirror else "dev", a.cache)


if __name__ == "__main__":
    main()
