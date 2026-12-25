"""Run the package fixture and disassemble the Triton kernels actually used."""

import argparse
import hashlib
import json
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from triton.runtime.jit import JITFunction

if __package__:
    from . import machine
else:
    import machine


class Trace:
    def __init__(self, inspect=None):
        self.inspect = inspect
        self.cache = {}
        self.ir = {}
        self.binaries = {}
        self.calls = Counter()
        self.seen = set()

    @contextmanager
    def capture(self):
        old = JITFunction.run
        self.seen = set()
        self.calls = Counter()

        def run(f, *args, **kwargs):
            kernel = old(f, *args, **kwargs)
            if not kwargs["warmup"]:
                name = f.__name__
                if kernel.hash not in self.cache:
                    asm = kernel.asm
                    buf = asm["cubin"]
                    sig = hashlib.sha256(buf).hexdigest()
                    self.cache[kernel.hash] = sig
                    if sig not in self.ir:
                        if self.inspect:
                            self.ir[sig] = self.inspect(asm, name)
                        else:
                            self.ir[sig] = {
                                "function": name,
                                "ptx_integer_mma": asm["ptx"].count("mma.sync"),
                            }
                        self.binaries[sig] = buf
                self.calls[name] += 1
                self.seen.add(self.cache[kernel.hash])
            return kernel

        with patch.object(JITFunction, "run", run):
            yield self

    def disassemble(self):
        return machine.collect(self.ir, self.binaries)


@torch.inference_mode()
def main():
    from infer import IntegersOnly, digest, example, network

    os.environ["DISABLE_PTXAS_OPT"] = "1"
    folder = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile",
        action="append",
        help="Only these profiles, defaults to every model",
    )
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not 1 <= args.batch <= 16:
        p.error("Batch size must be between 1 and 16")
    if (folder / "combined_infer.py").is_file():
        from combined_infer import load_model

        tag = "m04"
        settings = json.loads((folder / "profiles.json").read_text())["settings"]
    else:
        tag = "s16"
        settings = {
            d.name: json.loads((d / "fixture.json").read_text())
            for d in sorted((folder / "weights").iterdir())
        }
    trace = Trace()
    cases = {}
    for name in args.profile or settings:
        if name not in settings:
            p.error("Unknown profile")
        with trace.capture(), IntegersOnly() as guard:
            x = example(tag).repeat(args.batch, 1, 1, 1)
            if tag == "m04":
                model, info = load_model(name)
            else:
                _, model = network(folder / "weights" / name)
                info = settings[name]
            y = model(x)
            torch.cuda.synchronize()
        if any(
            digest({k: v[i : i + 1] for k, v in y.items()}) != info["output_sha256"]
            for i in range(args.batch)
        ):
            raise ValueError(("Fixture output differs", name))
        if tag == "m04" and model.counts[:, 0].any():
            raise OverflowError("State saturation")
        if not trace.calls["_quotient"] or not trace.calls["_matmul"]:
            raise ValueError("Missing quotient or matrix kernels")
        cases[name] = {
            "types": sorted(guard.types),
            "ops": guard.ops,
            "kernels": sorted(trace.seen),
        }
        print("Verified", name, len(trace.seen), flush=True)
        del model
    data = trace.disassemble()
    if args.out:
        with args.out.open("x") as f:
            json.dump({"cases": cases, "machine": data}, f, indent=2, sort_keys=True)
            f.write("\n")
    print(data["summary"])
    machine.require_integer(data["binaries"])


if __name__ == "__main__":
    main()
