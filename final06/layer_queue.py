"""Finite M04 supplement. The primary and supplemental workers have separate state."""

import argparse
import subprocess
import sys
from pathlib import Path

from .layer_plan import HERE, LAYERS, NEW, TRAINED, ZONES
from .protocol import ROOT, read
from .queue import execute, progress
from .worklist import Job


def plan():
    jobs = []

    def add(name, cmd, outputs, mib, after=()):
        if name in {j.name for j in jobs} or set(after) - {j.name for j in jobs}:
            raise ValueError((name, after))
        if isinstance(outputs, Path):
            outputs = (outputs,)
        jobs.append(Job("m04", name, cmd, outputs, mib, tuple(after)))

    def bundle(group, parent):
        root = LAYERS / group
        add(
            "pack-" + group,
            "final06.layer_formal build " + group,
            (root / "runtime/SHA256SUMS", root / "encoding.json", root / "locked.json"),
            7600,
            ["reference", parent],
        )
        cmd = str((root / "runtime/stream_infer.py").relative_to(ROOT))
        add(
            "machine-" + group,
            cmd
            + " --verify-all --machine --report "
            + str((root / "machine.json").relative_to(ROOT)),
            root / "machine.json",
            7600,
            ["pack-" + group],
        )

    def evaluate(name):
        group = name.split("-")[0]
        root = LAYERS / group
        add(
            "ap-" + name,
            "final06.layer_formal run " + name,
            (root / "audited" / (name + ".json"), root / "evidence" / (name + ".json")),
            8500,
            ["machine-" + group],
        )
        add(
            "paired-" + name,
            "final06.layer_formal paired " + name,
            root / "paired_draws" / (name + ".json"),
            0,
            ["ap-" + name],
        )

    add("reference", "final06.ap71", HERE / "reference71.json", 0)
    add("bits", "final06.layer_study bits", LAYERS / "bits.json", 7600, ["reference"])
    bundle("bit", "bits")
    # Start a full 104125-box comparison early, while the first QAT run is in flight.
    evaluate("bit-combined")
    for label in TRAINED:
        parents = ["train-" + k for k in ZONES] if label == "pair" else ["bits"]
        add(
            "train-" + label,
            "final06.layer_study " + label,
            LAYERS / (label + ".json"),
            10500,
            parents,
        )
    add(
        "confirm",
        "final06.layer_study decide",
        LAYERS / "comparison.json",
        8000,
        ["train-pair"],
    )
    bundle("fit", "confirm")
    for name in NEW:
        if name != "bit-combined":
            evaluate(name)
    return jobs


def publish():
    # A reporting problem cannot invalidate or interrupt an expensive GPU run.
    result = subprocess.run(
        [sys.executable, "-B", "-m", "final06.ap_view"], cwd=ROOT, check=False
    )
    if result.returncode:
        print("AP report needs attention", result.returncode, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "plan", "status"))
    arg = parser.parse_args().action
    if arg == "status":
        data = read(HERE / "queue.json")
        print(data["updated"], data["active"], data["counts"], data["gpu"])
        for row in data["jobs"]:
            if row["status"] in ("failed", "blocked"):
                print(row["id"], row.get("error", row.get("blocked_by")))
        return 0
    jobs = plan()
    if arg == "plan":
        for i, row in enumerate(progress(jobs), 1):
            print(i, row["id"], row["status"], row["command"])
        return 0
    if Path.cwd() != ROOT:
        raise SystemExit("Run at project root")
    return execute(jobs, directory=HERE, publish=publish)


if __name__ == "__main__":
    sys.exit(main())
