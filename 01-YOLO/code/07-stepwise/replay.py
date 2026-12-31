"""B1 person evaluation with a graph for the fixed-shape part only.

The original release supplies the network, coordinate functions and row filtering.
For each shape the first two outputs are audited against complete eager inference.
The reference replay must reproduce every W8 box before evaluating a new model.
"""

import importlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from final06 import system_detect
from final06.protocol import read, sha, write
from final06.system_eval import HERE

from .design import OUT


class Person:
    def __init__(self, net):
        self.net = net
        self.branch = importlib.import_module("b1")
        self.coords = importlib.import_module("s16_integer").coordinates
        self.capture = importlib.import_module("graph_replay").Replay
        self.dim = None
        self.graph = None

    def dense(self, x):
        return self.branch.people(self.net, self.net.trunk(x), self.coords)

    def __call__(self, x):
        if self.dim != tuple(x.shape):
            self.graph = None
            self.dim = tuple(x.shape)
            self.checks = 0

            def raw(box, score):
                return {"box": box, "score": score}

            # Keep dynamic confidence filtering outside capture. The parent
            # system_detect already runs this entire call under IntegersOnly.
            with patch.object(self.branch, "person_rows", raw):
                self.graph = self.capture(self.dense, x)
        raw = self.graph(x)
        rows = self.branch.person_rows(raw["box"], raw["score"])
        if self.checks < 2:
            eager = self.net(x)["detect"]
            if rows.dtype != eager.dtype or not torch.equal(rows, eager):
                raise ValueError(("B1 mismatch", self.dim, self.checks))
            self.checks += 1
        return {"detect": rows}


@contextmanager
def captured():
    original = system_detect.standalone

    @contextmanager
    def wrapper(root):
        with original(root) as api:
            cli = importlib.import_module("stream_infer")
            load = cli.load_model
            with patch.object(
                cli, "load_model", lambda *a, **kw: Person(load(*a, **kw))
            ):
                yield api

    with patch.object(system_detect, "standalone", wrapper):
        yield


def equivalence(run=False):
    folder = OUT / "equivalence"
    if run:
        write(folder / "sources.json", read(HERE / "sources.json"))
        with patch.object(system_detect, "HERE", folder), captured():
            system_detect.run("w8")
    ref = HERE / "detections/w8"
    actual = folder / "detections/w8"
    old = read(ref / "proof.json")
    new = read(actual / "proof.json")
    for k in (
        "profile",
        "source",
        "manifest",
        "qms",
        "bytes",
        "batch",
        "threshold",
        "images",
        "boxes",
        "boxes_sha256",
        "with_fp_opcode",
    ):
        if new[k] != old[k]:
            raise ValueError(("B1 W8 frame check failed", k))
    if (
        new["images"] != 5000
        or new["batch"] != 1
        or new["with_fp_opcode"]
        or len(new["shapes"]) != 28
        or new["boxes_sha256"] != sha(actual / "boxes.json")
        or sha(ref / "boxes.json") != new["boxes_sha256"]
        or new["source"] != sha(HERE / "sources.json")
    ):
        raise ValueError("Bad equivalence evidence")
    receipt = {
        "boxes": new["boxes"],
        "sha256": new["boxes_sha256"],
        "images": new["images"],
        "reference": sha(ref / "proof.json"),
        "audit": sha(actual / "proof.json"),
        "implementation": sha(Path(__file__)),
    }
    file = folder / "verified.json"
    if run:
        write(file, receipt)
    if read(file) != receipt:
        raise ValueError("Unverified replay")
    return receipt


def detect(tag, folder):
    equivalence()
    with captured():
        system_detect.run(tag, bundle=folder)
