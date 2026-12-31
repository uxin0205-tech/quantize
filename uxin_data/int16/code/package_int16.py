"""Assemble and validate both direct-INT16 runtimes without changing the selected QMS."""

import importlib
import os
import sys
from pathlib import Path

from direct16 import build, load, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ROOT / ".work/quantize"
DEPLOY = ENGINE / "deploy/06-int16"
OUT = ROOT / ".work/verify-int16"
sys.path[:0] = [str(ROOT / "uxin_data/yolo_bbathead/code"), str(ENGINE)]
from final06.protocol import PUB, read, sha, write

MODELS = {"s16": "balanced", "m04": "w6467"}


def stage_all():
    from final06.runtime import members, stage, verify_tree

    folder = build(ROOT)
    verify(folder)
    files = sorted(folder.glob("*.bin")) + [folder / "layout.json"]
    text = "".join(f"{sha(p)}  {p.name}\n" for p in files)
    (folder / "SHA256SUMS").write_text(text)
    (folder / "rom_read.py").write_bytes((HERE / "direct16.py").read_bytes())
    for tag, profile in MODELS.items():
        source = PUB / ("06-" + tag)
        dest = DEPLOY / source.name
        old = ENGINE / "deploy/06-delta" / source.name
        verify_tree(source)
        verify_tree(old)
        # Retain the locked selection and its prediction fixtures but start with the
        # upstream literal kernels, never the archived delta-based implementation.
        spec = read(old / "fixtures.json")
        assert spec["default"] == profile and list(spec["profiles"]) == [profile]
        qms = "models/" + spec["profiles"][profile]["weight"] + ".qms"
        assert sha(source / qms) == sha(old / qms) == spec["files"][profile]
        data = {
            f: (source / f).read_bytes() for f in members(source) if f.endswith(".py")
        }
        data[qms] = (source / qms).read_bytes()
        data["fixtures.json"] = (old / "fixtures.json").read_bytes()
        data["direct16.py"] = (HERE / "direct16.py").read_bytes()
        src = data["stream_infer.py"].decode()
        needle = "    return model\n"
        assert src.count(needle) == 1
        src = src.replace(
            needle,
            """    from direct16 import bind
    return bind(model, source.parent / "rom", tag)
""",
        )
        data["stream_infer.py"] = src.encode()
        print("Staged", tag, stage(dest, data))
        verify_tree(dest)


def verify_gpu():
    import torch
    from adaptive.resident_measure import standalone
    from final06.runtime import verify_tree
    from research06.tables import ROOT as REFERENCE
    from research06.tables import inputs

    tag = os.environ["BBAT_VERIFY_TAG"]
    folder = DEPLOY / ("06-" + tag)
    verify_tree(folder)
    profile = MODELS[tag]
    tables = load(DEPLOY / "rom", tag)
    audit = read(REFERENCE / (tag + ".json"))
    expected = read(REFERENCE / (tag + "-deployment.json"))
    assert (
        expected["qms"] == audit["qms"] == sha(folder / "models" / (profile + ".qms"))
    )
    samples = list(inputs(tag, 12))
    assert len(samples) == 12
    with standalone(folder) as api, torch.inference_mode():
        cli = importlib.import_module("stream_infer")
        evidence = cli.verify(folder, [profile], machine=True)
        with api.IntegersOnly() as guard:
            net = cli.load_model(folder=folder)
            if tag == "s16":
                actual = {
                    "logistic": net.logistic,
                    "spline": net.spline,
                    **{k: t.words for k, t in net.tables.items()},
                }
            else:
                actual = {**net.lut, "scan_nodes": net.sp}
            unique = {id(t): t for t in actual.values()}
            assert len(unique) == len(tables)
            assert all(t.dtype == torch.int16 for t in unique.values())
            for name, (_, words) in tables.items():
                assert actual[name].contiguous().cpu().numpy().tobytes() == words
            values = [api.digest(net(x)) for x in samples]
        assert values == audit["outputs"] == expected["outputs"] and guard.ops > 0
    proof = {
        "model": tag,
        "profile": profile,
        "qms": audit["qms"],
        "tables": len(tables),
        "storage": "signed INT16",
        "bytes": sum(v.nbytes for v in unique.values()),
        "manifest": evidence["manifest"],
        "rom": sha(DEPLOY / "rom" / (tag + "-int16.bin")),
        "fixed_inputs": len(samples),
        "outputs": values,
        "integer_ops": guard.ops,
        "dtypes": sorted(guard.types),
        "kernels": evidence["machine"]["summary"]["kernels"],
    }
    write(OUT / tag / (tag + ".json"), proof)
    print(
        tag,
        proof["bytes"],
        "B, 12 exact real inputs",
        proof["kernels"],
        "verified kernels",
    )


def activate():
    import tempfile

    from final06.runtime import verify_tree

    for tag, profile in MODELS.items():
        folder = DEPLOY / ("06-" + tag)
        verify_tree(folder)
        check = read(OUT / tag / (tag + ".json"))
        if (
            check["manifest"] != sha(folder / "SHA256SUMS")
            or check["rom"] != sha(DEPLOY / "rom" / (tag + "-int16.bin"))
            or check["profile"] != profile
            or check["fixed_inputs"] != 12
        ):
            raise ValueError("New bundle is not verified")
    verify(DEPLOY / "rom")
    current = ROOT / "03-Combined/deployment/current"
    if current.is_symlink() and current.resolve() == DEPLOY:
        return
    if not current.is_symlink() or current.resolve() != ENGINE / "deploy/06-delta":
        raise ValueError("Unexpected active deployment, preserving it")
    with tempfile.TemporaryDirectory(dir=current.parent) as tmp:
        new = Path(tmp) / "current"
        new.symlink_to(os.path.relpath(DEPLOY, current.parent))
        new.replace(current)
    assert current.resolve() == DEPLOY
    print("Using", current.resolve())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please enable assertions")
    action = sys.argv[1] if len(sys.argv) == 2 else ""
    if action == "build":
        stage_all()
    elif action == "activate":
        activate()
    elif action == "worker":
        from run import worker

        worker(verify_gpu)
    elif action in MODELS:
        from run import run

        os.environ["BBAT_VERIFY_TAG"] = action
        OUT.mkdir(exist_ok=True)
        run(OUT / action, [OUT / action / (action + ".json")], __file__)
    else:
        raise SystemExit("Choose build, s16, m04, or activate")
