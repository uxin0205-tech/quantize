"""Trace the deployed integer formats, compiled Triton variants and batch invariance."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton
from triton.runtime.jit import JITFunction

from bitstorage import load_fields
from infer import IntegersOnly, example, network
from infer import digest as output_digest
from region_layout import ROOT, read, write

from .data import digest, study
from .package import verify_bundle
from .selection import verify_ledgers

# A type check is distinct from a machine-instruction audit after PTX assembly.
FLOAT_IR = re.compile(r"(?:\b|(?<=x))(?:bf16|tf32|f(?:8\w*|16|32|64))\b")
FLOAT_PTX = re.compile(r"\.(?:f(?:16|32|64)|bf16|tf32|e[45]m[23])(?:x[24])?\b")
INT_DOT = re.compile(
    r"\btt\.dot\b.*:\s*tensor<[\dx]+xi8>\s*\*\s*tensor<[\dx]+xi8>\s*->\s*tensor<[\dx]+xi32>"
)
KERNELS = {
    "m04": {"_product", "_depth", "_matmul", "_recode", "_scan_inputs", "_state"},
    "s16": {"_product", "_matmul", "_recode", "_silu"},
}


def file_types(folder):
    """Count stored array elements, also rejecting float literals in JSON."""
    counts = Counter()

    def reject(s):
        raise TypeError(("Unexpected real-valued literal", s))

    for file in folder.glob("*.json"):
        json.loads(file.read_text(), parse_float=reject, parse_constant=reject)

    def collect(items):
        for name, array in items:
            if array.dtype.kind not in "iub":
                raise TypeError((name, array.dtype))
            counts[str(array.dtype)] += int(array.size)

    collect(load_fields(folder, read(folder / "index.json")).items())
    for file in folder.glob("*.npz"):
        with np.load(file, allow_pickle=False) as z:
            collect(z.items())
    return dict(counts)


def intermediate(asm, function):
    ttir = [
        s.split(" loc(")[0]
        for s in asm["ttir"].splitlines()
        if not s.lstrip().startswith("#")
    ]
    ptx = [s.split("//")[0] for s in asm["ptx"].splitlines()]
    # Triton can print the default inputPrecision attribute even with i8 inputs.
    # Validate all three tensor types before separating that attribute from data.
    dots = [s for s in ttir if "tt.dot " in s]
    if any(not INT_DOT.search(s) for s in dots):
        raise ValueError(("Unexpected dot operand types", function, dots[:1]))
    attr = "inputPrecision = tf32"
    float_ir = [
        s
        for s in ttir
        if FLOAT_IR.search(s.replace(attr, "") if INT_DOT.search(s) else s)
    ]
    float_ptx = [s for s in ptx if FLOAT_PTX.search(s)]
    if float_ir or float_ptx:
        raise ValueError(
            ("Unexpected floating type", function, float_ir[:2], float_ptx[:2])
        )
    immas = [s for s in ptx if "mma.sync" in s]
    if (dots and not immas) or any(".s32.s8.s8.s32" not in s for s in immas):
        raise ValueError(
            ("Missing signed integer matrix multiply", function, immas[:1])
        )
    return {
        "function": function,
        "ttir_sha256": hashlib.sha256(asm["ttir"].encode()).hexdigest(),
        "ptx_sha256": hashlib.sha256(asm["ptx"].encode()).hexdigest(),
        "ptx_integer_division": sum(
            bool(re.search(r"\b(?:div|rem)\.[su](?:32|64)\b", s)) for s in ptx
        ),
        "ptx_integer_mma": len(immas),
        "ttir_i8_dots": len(dots),
        "ttir_i8_dots_with_default_precision_attribute": sum(attr in s for s in dots),
        "floating_operand_types": 0,
    }


def scenarios(tag):
    base = example(tag)
    n, c, h, w = base.shape
    ij = torch.arange(h * w, device="cuda", dtype=torch.int32)
    check = (((ij % w + ij // w) & 1) * 255).byte().reshape(n, 1, h, w)
    return torch.cat(
        [
            base,
            torch.zeros_like(base),
            torch.full_like(base, 255),
            check.expand(n, c, h, w),
        ]
    )


def single_pass(
    tag,
    folder,
    batch,
    kernels,
    cache,
    *,
    customize=None,
    expected_first=None,
    required=None,
):
    fixture = read(folder / "fixture.json")
    original = JITFunction.run
    calls = Counter()
    used = set()

    def trace(f, *args, **kwargs):
        k = original(f, *args, **kwargs)
        if not kwargs["warmup"]:
            name = f.__name__
            key = k.hash
            if key not in cache:
                asm = k.asm
                sig = hashlib.sha256(asm["cubin"]).hexdigest()
                cache[key] = sig
                if sig not in kernels:
                    kernels[sig] = intermediate(asm, name)
            used.add(cache[key])
            calls[name] += 1
        return k

    with patch.object(JITFunction, "run", trace), IntegersOnly() as guard:
        found, model = network(folder)
        if customize is not None:
            model = customize(model)
        outputs = model(batch)
        torch.cuda.synchronize()
    if required is None:
        required = KERNELS[tag]
    if found != tag or model.unused or not required.issubset(calls):
        raise ValueError((found, model.unused, calls))
    if any(
        t.dtype not in (torch.int16, torch.int8) or t.shape[0] != len(batch)
        for t in outputs.values()
    ):
        raise ValueError("Missing packed integer outputs")
    first = {k: t[:1] for k, t in outputs.items()}
    if expected_first is None:
        expected_first = fixture["output_sha256"]
    if output_digest(first) != expected_first:
        raise ValueError("Batch context changed fixture output")
    if digest(folder / "weights.bin") != fixture["payload_sha256"]:
        raise ValueError("Payload differs from fixture")
    row = {
        "payload_sha256": fixture["payload_sha256"],
        "stored_elements": file_types(folder),
        "torch_op_count": guard.ops,
        "torch_types": sorted(guard.types),
        "kernels": sorted(used),
        "calls": dict(calls),
        "output_hashes": output_digest(outputs),
        "first_equals_fixture": True,
    }
    if tag == "m04":
        row["scans"] = model.counts.tolist()
        if sum(n for c, n in row["scans"]) != len(batch) * 847872:
            raise ValueError("Missing scans")
    return row


@torch.inference_mode()
def audit(tag, out):
    root = ROOT / "release_adaptive"
    lock = verify_ledgers(tag)
    archive = {"m04": "m04-3338", "s16": "s16-6656"}[tag]
    variants = {}
    for bundle in (tag, archive):
        verify_bundle(bundle, root)
        for path in (root / bundle).glob("*.py"):
            if digest(path) != digest(ROOT / path.name):
                raise ValueError(("Different deployed operator", path.name))
        for folder in sorted((root / bundle / "weights").iterdir()):
            if bundle == tag and (
                digest(folder / "weights.bin")
                != lock["chosen"][folder.name]["payload_sha256"]
            ):
                raise ValueError("Wrong release")
            variants[bundle + "/" + folder.name] = folder
    if len(variants) != {"s16": 4, "m04": 6}[tag]:
        raise ValueError("Incomplete set of deployment archives")
    batch = scenarios(tag)
    kernels = {}
    cache = {}
    rows = {}
    for label, folder in variants.items():
        row = single_pass(tag, folder, batch, kernels, cache)
        rows[label] = row
        print(label, row["calls"], row.get("scans", []), flush=True)
    report = {
        "tag": tag,
        "input": ["published_fixture", "black", "white", "one_pixel_checkerboard"],
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "cases": rows,
        "triton_cubin": kernels,
    }
    print(
        "compiled kernels",
        len(kernels),
        Counter(v["function"] for v in kernels.values()),
    )
    write(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(KERNELS))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    audit(args.tag, args.out or study(args.tag) / "precision.json")
