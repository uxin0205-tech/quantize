"""Strict integer inference from one .qms weight file. Run inside an extracted release."""

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    os.environ["DISABLE_PTXAS_OPT"] = "1"

ROOT = Path(__file__).resolve().parent


def options(folder=ROOT):
    return json.loads((Path(folder) / "fixtures.json").read_text())


class Member(BytesIO):
    """A fresh cursor for NumPy plus the read-only methods used by the model loader."""

    def read_bytes(self):
        return self.getvalue()

    def read_text(self):
        return self.getvalue().decode("utf-8")

    def exists(self):
        return True


class ModelFiles:
    """The unpacked model stays in memory. Missing entries fail before any disk lookup."""

    def __init__(self, files):
        self.files = files

    def __truediv__(self, name):
        return Member(self.files[name])


def load_model(profile=None, folder=ROOT):
    """Decode one model in RAM and construct its integer GPU operators."""
    from stream_decode import recover

    from infer import network

    source = Path(folder)
    spec = options(source)
    row = spec["profiles"][profile or spec["default"]]
    key = row["weight"]
    blob = (source / "models" / (key + ".qms")).read_bytes()
    if hashlib.sha256(blob).hexdigest() != spec["files"][key]:
        raise ValueError("Wrong weight file")
    tag, model = network(ModelFiles(recover(blob)))
    if tag != spec["tag"] or model.unused:
        raise ValueError("Unexpected network fields")
    if tag == "m04" and row["mode"] != "base":
        from narrow_m04 import Narrow
        from packed_activations import install

        operands, feature = spec["modes"][row["mode"]]
        install(model, operands, None)
        if feature:
            model = Narrow(model, feature)
    return model


def evaluate(model, x, batch, graph=False):
    """Use a fixed graph on full batches. Run a final short batch with the integer model."""
    from graph_replay import Replay

    from infer import IntegersOnly

    if not 1 <= batch <= 16:
        raise ValueError("Expected batch 1 to 16")
    compiled = (
        Replay(model, x[:batch], audit=IntegersOnly)
        if graph and len(x) >= batch
        else None
    )
    answers = []
    for group in x.split(batch):
        execute = compiled if compiled is not None and len(group) == batch else model
        answers.append(execute(group))
    return {k: torch.cat([v[k] for v in answers]) for k in answers[0]}


@torch.inference_mode()
def verify(folder, profiles, *, machine=False, graph=False):
    from infer import IntegersOnly, digest, example

    spec = options(folder)
    trace = None
    if machine:
        from machine import require_integer
        from strict_check import Trace

        trace = Trace()
    checks = {}
    for label in profiles:
        expected = spec["profiles"][label]
        with trace.capture() if trace else nullcontext(), IntegersOnly() as guard:
            net = load_model(label, folder)
            x = example(spec["tag"])
            y = evaluate(net, x, 1, graph)
            torch.cuda.synchronize()
        if digest(y) != expected["output_sha256"] or not guard.ops:
            raise ValueError(("Example differs", label))
        if spec["tag"] == "m04" and net.counts.tolist() != expected["scans"]:
            raise ValueError(("Scan mismatch", label))
        checks[label] = {
            "ops": guard.ops,
            "types": sorted(guard.types),
            "outputs": digest(y),
        }
        if trace:
            if not trace.calls["_quotient"] or not trace.calls["_matmul"]:
                raise ValueError("Missing integer quotient or attention")
            checks[label]["kernels"] = sorted(trace.seen)
        print("Verified", label, guard.ops, flush=True)
        del net
    out = {
        "tag": spec["tag"],
        "profiles": checks,
        "graph": graph,
        "manifest": hashlib.sha256(
            (Path(folder) / "SHA256SUMS").read_bytes()
        ).hexdigest(),
    }
    if trace:
        dis = trace.disassemble()
        require_integer(dis["binaries"])
        out["machine"] = dis
        print(
            "Checked",
            dis["summary"]["kernels"],
            "custom kernels, zero floating-point opcodes",
            flush=True,
        )
    return out


@torch.inference_mode()
def main():
    from infer import IntegersOnly, load_rgb

    spec = options()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile", choices=tuple(spec["profiles"]), default=spec["default"]
    )
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--batch", type=int, choices=range(1, 17), default=1)
    p.add_argument(
        "--graph", action="store_true", help="Replay full batches on this CUDA stream"
    )
    p.add_argument("--verify", action="store_true")
    p.add_argument("--verify-all", action="store_true")
    p.add_argument(
        "--machine",
        action="store_true",
        help="Inspect compiled instructions when verifying",
    )
    p.add_argument(
        "--audit", action="store_true", help="Check PyTorch dtypes while computing"
    )
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.verify or a.verify_all:
        if a.input or a.out or a.batch != 1:
            p.error(
                "Fixture verification uses batch 1 and takes no input or output array"
            )
        rows = spec["profiles"] if a.verify_all else [a.profile]
        data = verify(ROOT, rows, machine=a.machine, graph=a.graph)
        if a.report:
            with a.report.open("x") as f:
                json.dump(data, f, indent=2, sort_keys=True)
                f.write("\n")
        return
    if (
        a.machine
        or a.report
        or not a.input
        or not a.out
        or a.out.suffix != ".npz"
        or a.out.exists()
    ):
        p.error("Provide an input and a new .npz output, or use --verify")
    with IntegersOnly() if a.audit else nullcontext():
        model = load_model(a.profile)
        x = load_rgb(a.input)
        if list(x.shape[1:]) != spec["input"]:
            raise ValueError(("Expected NCHW RGB", spec["input"]))
        result = evaluate(model, x, a.batch, a.graph)
        torch.cuda.synchronize()
    if spec["tag"] == "m04":
        print("SS2D counts", model.counts.tolist())
    with a.out.open("xb") as f:
        np.savez(f, **{k: v.contiguous().cpu().numpy() for k, v in result.items()})
    print(a.profile, len(x), "samples", a.out)


if __name__ == "__main__":
    main()
