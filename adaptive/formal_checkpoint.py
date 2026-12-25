"""Resume long COCO runs at complete 3,200-crop boundaries with fresh metric state."""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import region_formal
from region_layout import read

from .data import digest
from .graph_replay import Replay

CHUNK = 100
DTYPES = {"xy": torch.int16, "score": torch.int16, "selected": torch.int8}
ENTRY = region_formal.load
STUDIES = ("two", "scale6", "twin", "routing", "levels", "switch", "six")


class Input:
    """Hash each RGB batch only once when evaluating several models on it."""

    def __init__(self):
        self.batch = self.tag = None

    def __call__(self, rgb):
        if rgb is not self.batch:
            self.batch = rgb
            self.tag = hashlib.sha256(rgb.contiguous().cpu().numpy()).hexdigest()
        return self.tag


class Saved:
    def __init__(self, model, folder, stamp, inputs, graph=False):
        self.net = model
        self.counts = model.counts
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.inputs = inputs
        self.identity = {**stamp, "graph": graph}
        self.graph = graph
        self.execute = None
        self.pos = 0
        self.width = None

    def start(self, rgb):
        self.start_count = self.counts.clone()
        self.path = self.folder / f"{self.pos:05d}"
        self.signed = {
            **self.identity,
            "start": self.pos,
            "batch": len(rgb),
            "chunk": CHUNK,
        }
        self.prior = self.path.exists()
        if self.prior:
            meta = read(self.path / "header.json")
            fn = self.path / "integer.npz"
            if meta["run"] != self.signed or digest(fn) != meta["sha256"]:
                raise ValueError(("Changed checkpoint or unexpected run", self.path))
            self.images = meta["inputs"]
            with np.load(fn, allow_pickle=False) as doc:
                if set(doc.files) != set(DTYPES) | {"scans"}:
                    raise ValueError("Unexpected cached tensor")
                self.stored = {
                    k: torch.from_numpy(doc[k]).to(rgb.device) for k in doc.files
                }
            if (
                len(self.images) != CHUNK
                or self.stored["scans"].shape != (CHUNK, 4, 2)
                or self.stored["scans"].dtype != torch.int64
                or any(t.shape[0] != CHUNK for t in self.stored.values())
            ):
                raise ValueError("Invalid cache shapes")
        else:
            self.images = []
            self.stored = {k: [] for k in (*DTYPES, "scans")}

    def commit(self):
        if len(self.images) != CHUNK:
            raise ValueError("Incomplete checkpoint")
        with TemporaryDirectory(dir=self.folder) as tmp:
            stage = Path(tmp) / "done"
            stage.mkdir()
            fn = stage / "integer.npz"
            tensors = {k: torch.stack(v).cpu().numpy() for k, v in self.stored.items()}
            np.savez(fn, **tensors)
            meta = {"run": self.signed, "inputs": self.images, "sha256": digest(fn)}
            (stage / "header.json").write_text(json.dumps(meta, separators=(",", ":")))
            stage.rename(self.path)

    def forward(self, rgb, check):
        if not self.graph:
            return self.net(rgb)
        if self.execute is None:
            self.execute = Replay(self.net, rgb)
        if check:
            before = self.counts.clone()
            direct = self.net(rgb)
            after = self.counts.clone()
            self.counts.copy_(before)
        out = self.execute(rgb)
        if check and (
            not torch.equal(self.counts, after)
            or any(not torch.equal(out[k], direct[k]) for k in DTYPES)
        ):
            raise ValueError("Different graph replay and direct result")
        return out

    def __call__(self, rgb):
        i = self.pos % CHUNK
        if self.width is None:
            self.width = len(rgb)
        if len(rgb) != self.width:
            # The short final batch is always evaluated directly and never cached.
            if len(rgb) >= self.width or (i and self.prior):
                raise ValueError("Changed batch dimensions")
            return self.net(rgb)
        if i == 0:
            self.start(rgb)
        mark = self.inputs(rgb)
        if self.prior:
            if self.images[i] != mark:
                raise ValueError(("Different input order", self.pos))
            out = {k: self.stored[k][i] for k in DTYPES}
            expected = self.start_count + self.stored["scans"][i]
            if i == 0:
                fresh = self.net(rgb)
                if any(
                    not torch.equal(fresh[k], out[k]) for k in DTYPES
                ) or not torch.equal(expected, self.counts):
                    raise ValueError(("First batch replay mismatch", self.path))
            self.counts.copy_(expected)
        else:
            out = self.forward(rgb, check=i == 0)
            self.images.append(mark)
            for k in DTYPES:
                self.stored[k].append(out[k].clone())
            self.stored["scans"].append(self.counts - self.start_count)
            if i + 1 == CHUNK:
                self.commit()
        if out.keys() != DTYPES.keys() or any(
            v.dtype != DTYPES[k]
            or v.shape != (len(rgb), 17, *((2,) if k == "xy" else ()))
            for k, v in out.items()
        ):
            raise ValueError("Changed output signature")
        self.pos += 1
        return out


def main(study, batch, graph):
    shared = Input()

    def load(tag, key, study=None):
        if tag != "m04" or not study:
            raise ValueError("Supports locked M04 studies only")
        net = ENTRY(tag, key, study)
        path = study / "packed" / key
        stamp = {
            "model": digest(path / "index.json"),
            "payload": digest(path / "weights.bin"),
            "lock": digest(study / "locked.json"),
            "program": digest(Path(__file__)),
            "network": digest(Path(region_formal.__file__).with_name("m04_integer.py")),
            "torch": str(torch.__version__),
        }
        return Saved(net, study / "coco_chunks" / key, stamp, shared, graph)

    args = [study + "_study", "formal", "--batch", str(batch)]
    with patch.object(region_formal, "load", load), patch.object(sys, "argv", args):
        runpy.run_module("adaptive." + study + "_study", run_name="__main__")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--batch", type=int, choices=range(1, 6), default=4)
    p.add_argument("--graph", action="store_true")
    a = p.parse_args()
    main(a.study, a.batch, a.graph)
