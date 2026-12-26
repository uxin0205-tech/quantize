"""Test frozen QAT variants on the same COCO person boxes with paired AP differences."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from adaptive.act_formal import evaluate_models
from adaptive.formal_checkpoint import Input, Saved
from adaptive.m04_data import prepare
from adaptive.m04_paired import DRAWS, SEED, bootstrap
from adaptive.machine import require_integer
from adaptive.stream_coco import Strict, stamp
from adaptive.strict_audit import active

from .pose_bundle import STUDY, profiles
from .protocol import PUB, read, sha, write
from .runtime import verify_tree

RUNTIME = PUB / "06-m04-qat"


# Original fixed-detector split, including order. Reproduced by W6467 and W3338.
CROP_IDS = "35d08b15947710966fdd31076f426ff6e9005a74a872005a8f19322bd01d1aa0"


@dataclass(frozen=True)
class PoseEvaluation:
    study: Path
    runtime: Path

    def identify(self, k):
        entry = read(self.study / "encoding.json")[k]
        return {
            "weights": entry["raw"]["payload_sha256"],
            "stream": entry["file_sha256"],
            "package": sha(self.runtime / "SHA256SUMS"),
        }, sha(self.study / "locked.json")

    def folder(self, k):
        return self.study / "formal" / k / "coco"

    def validate(self, k):
        path = self.folder(k)
        row = read(path / "scores.json")
        d = row["results"]
        info, lock = self.identify(k)
        scans = d["scan_saturations_updates"]
        if (
            row["model"] != "m04"
            or row["split"] != "val"
            or row["payload_sha256"] != info["weights"]
            or row["crop_ids"] != CROP_IDS
            or row["identity"] != info
            or row["lock"] != lock
            or row["matches"] != sha(path / "integer.matches.npz")
            or (d["crops"], d["images"]) != (104125, 5000)
            or any(a for a, _ in scans)
            or sum(b for _, b in scans) != 104125 * 847872
        ):
            raise ValueError("Incomplete formal COCO evaluation")
        return row["crop_ids"]

    @torch.inference_mode()
    def run(self, name):
        if name not in read(self.study / "encoding.json"):
            raise ValueError("Use a frozen profile")
        verify_tree(self.runtime)
        prepare()
        marker = self.study / "evidence" / (name + ".json")
        if marker.exists() and self.folder(name).exists():
            self.validate(name)
            return
        with (
            active(self.runtime, True) as runtime,
            TemporaryDirectory(dir=self.study) as d,
        ):
            model = Strict(name, self.runtime, runtime)
            signature = {
                **stamp(self.runtime),
                "label": name,
                "protocol": sha(Path(__file__)),
            }
            net = Saved(model, self.study / "chunks" / name, signature, Input())
            if not self.folder(name).exists():
                evaluate_models(
                    {name: net}, Path(d), self.identify, self.folder, self.validate
                )
            else:
                # Recover from an interruption after score commit and before disassembly.
                from infer import example

                model(example("m04").expand(16, -1, -1, -1).contiguous())
            machine = model.trace.disassemble()
            require_integer(machine["binaries"])
            proof = {
                "crop_ids": self.validate(name),
                "binaries": len(machine["binaries"]),
                "machine": machine["summary"],
                "types": sorted(model.types),
                "identity": self.identify(name),
            }
            write(marker, proof)
            print(name, proof, flush=True)


PRIMARY = PoseEvaluation(STUDY, RUNTIME)
validate = PRIMARY.validate


def run(name):
    if name not in profiles()[0]:
        raise ValueError("Use a frozen profile")
    PRIMARY.run(name)


def compare():
    keys, default = profiles()
    if len({validate(k) for k in keys}) != 1:
        raise ValueError("Different pose boxes")
    (STUDY / "paired_draws").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = dict(zip(keys, pool.map(bootstrap, keys, repeat(STUDY)), strict=True))
    if len({v["membership"] for v in data.values()}) != 1:
        raise ValueError("Different image and annotation IDs")
    pairs = [
        ("spatial", k) for k in ("plain", "vector", "rolled", "parent", "previous")
    ]
    pairs.extend([(k, "parent") for k in ("plain", "vector", "rolled")])
    if default != "previous":
        pairs.append((default, "previous"))
    rows = {}
    for a, b in pairs:
        delta = np.array(data[a]["draws"]) - np.array(data[b]["draws"])
        rows[a + "_minus_" + b] = {
            "delta": data[a]["point"] - data[b]["point"],
            "CI95": np.percentile(delta, [2.5, 97.5]).tolist(),
        }
    doc = {
        "profiles": keys,
        "chosen": default,
        "AP": {k: v["point"] for k, v in data.items()},
        "differences": rows,
        "draws": DRAWS,
        "seed": SEED,
        "boxes": 104125,
        "images": 5000,
        "adjusted": False,
    }
    write(STUDY / "paired.json", doc)
    print(doc, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=(
            "parent",
            "plain",
            "spatial",
            "rolled",
            "vector",
            "previous",
            "compare",
        ),
    )
    arg = p.parse_args().action
    if arg == "compare":
        compare()
    else:
        run(arg)
