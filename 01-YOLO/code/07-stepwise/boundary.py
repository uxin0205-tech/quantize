"""Isolated inter-layer activation experiment with identical YOLO weights."""

import gc
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from adaptive.dev import Features
from adaptive.strict_div import coordinates
from final06 import b1
from final06.person import example
from final06.protocol import BASE, read, sha, write
from final06.s16_study import reduced
from infer import digest
from study27.baseball import locations

from .design import OUT, VIEWS, physical
from .storage8 import install

DIR = OUT / "activation"


@contextmanager
def packaged(mode):
    import infer
    from final06 import person_bundle

    network = infer.network
    build = person_bundle.scripts

    def make(*args, **kwargs):
        tag, net = network(*args, **kwargs)
        if tag != "s16":
            raise ValueError(tag)
        return tag, install(net, mode)

    def scripts(parent):
        blobs = dict(build(parent))
        blobs["storage8.py"] = Path(__file__).with_name("storage8.py").read_bytes()
        blobs["s16_integer.py"] += (
            f"""
from storage8 import Storage8
class StoredS16(Storage8, S16):
    mode={mode!r}
S16=StoredS16
"""
        ).encode()
        return blobs

    with (
        patch.object(infer, "network", make),
        patch.object(person_bundle, "scripts", scripts),
    ):
        yield


def context(mode):
    return packaged(mode) if mode is not None else nullcontext()


def reference(view, key):
    path = OUT / "budget/repeat" / view / (key + ".json")
    return read(path if path.is_file() else OUT / view / path.name)


def probe(net, mode):
    pixels = example()
    expected = digest(b1.forward(net, pixels, coordinates))
    audit = []
    install(net, mode, audit)
    levels = net.trunk(pixels)
    net.audit = None
    nodes = [r for r in audit if r["route"]]
    if [r["name"] for r in nodes] != ["C3", "C4", "P5", "P4", "P3", "M4", "M5"]:
        raise ValueError("Missing stored features")
    if sum(x["codes"] + x["scales"] for x in nodes[-3:]) != sum(
        z.nbytes for z in levels
    ) or any(
        r["codes"] * 4 != r["wide"] or r["scales"] * 4 != r["codes"] for r in nodes
    ):
        raise ValueError("Feature bytes")
    if sum(1 for r in audit if r.get("signs")) != (4 if mode == "signs" else 0):
        raise ValueError("Q/K inventory")
    b1.check_geometry(net, levels, coordinates)
    actual = digest(b1.forward(net, pixels, coordinates))
    if mode == "routes" and expected != actual:
        raise ValueError("Fan-out encoding changed the single-frame fixture")
    del levels
    return {
        "shape": list(pixels.shape),
        "initial": expected,
        "packed": actual,
        "audit": audit,
    }


@torch.inference_mode()
def development():
    from adaptive.data import CrossDomain

    from .calibration import LocalBank
    from .validate import design

    plan = design()
    bank = LocalBank()
    data = CrossDomain()
    identity = {
        "plan": sha(OUT / "formal-plan.json"),
        "implementation": sha(Path(__file__).with_name("storage8.py")),
        "test": sha(Path(__file__)),
    }
    cases = [BASE, plan["models"][plan["activation_parent"]]]
    for key in cases:
        ref = reference("dev", key)
        if data.data != ref["data"]:
            raise ValueError("Changed activation split")
        for mode in plan["activation"].values():
            target = DIR / (key + "-" + mode + ".json")
            if target.is_file():
                if read(target)["identity"] != identity:
                    raise ValueError("Changed activation evidence")
                continue
            with TemporaryDirectory(dir=OUT) as tmp:
                net, record, meta = reduced(bank, physical(key), Path(tmp))
                if (
                    meta != ref["one_class"]
                    or record["payload_sha256"] != ref["payload_sha256"]
                ):
                    raise ValueError("Activation experiment changed weights")
                result = {
                    "identity": identity,
                    "mode": mode,
                    "key": key,
                    "one_class": meta,
                    "fixture": probe(net, mode),
                }
                for view in VIEWS:
                    engine = Features(view == "mirror")
                    engine.attach(net, (), False)
                    measured = data.score(engine, Path(tmp))
                    original = reference(view, key)
                    if mode == "routes" and original["metrics"] != measured["metrics"]:
                        raise ValueError("Fan-out encoding changed development metrics")
                    result[view] = measured
                    print(
                        "activation", mode, key, view, measured["metrics"], flush=True
                    )
                    del engine
                write(target, result)
                del net.head
                del net
            gc.collect()
            torch.cuda.empty_cache()
    write(
        DIR / "complete.json",
        {
            "identity": identity,
            "runs": {
                key + "-" + mode: sha(DIR / (key + "-" + mode + ".json"))
                for key in cases
                for mode in plan["activation"].values()
            },
        },
    )


if __name__ == "__main__":
    with locations():
        development()
