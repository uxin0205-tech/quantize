"""Turn fixed checkpoints into deployable single-class INT16-LUT models. No-flip only."""

import gc
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType
from unittest.mock import patch

from config import (
    CASES,
    DEPLOY,
    FITS,
    ORIGIN,
    PRIOR,
    PROTOCOL,
    ROM,
    SEEDS,
    VIEWS,
    WORK,
    fit_path,
    key,
    locked,
    model_path,
    read,
    score_path,
    sha,
    tag,
    weights,
    write,
)
from rates import ALL, BEST, FINISH, selected, variant, variant_key
from run import run, worker
from study27.control import current

REGISTRY = WORK / "c6-models.json"
SYS = WORK / "system"


def configurations():
    d = read(BEST)["divisor"]
    return {
        **{n: key(*spec) for n, spec in CASES.items() if spec[0] == 6},
        **{
            n: variant_key(*spec[:2], d=d)
            for n, spec in selected(d).items()
            if spec[0] == 6
        },
    }


def freeze():
    assert locked() == sha(PROTOCOL)
    end = read(FINISH)
    assert end["selection"] == sha(BEST)
    d = read(BEST)["divisor"]
    programs = configurations()
    assert len(programs) == 7
    plan = {}
    for name, config in programs.items():
        backbone, neck, det, sport = config.split("_")
        assert (det, sport) == ("vp7", "vh6") and backbone == "vp6"
        b = int(backbone[-1])
        if neck == "nh5":
            seed = None
            assert name == tag(b)
            recipe = "PTQ"
            fit = None
        else:
            fit = read(fit_path(name))
            seed = fit["recipe"]["seed"]
            assert (
                seed in SEEDS
                and fit["key"] == config
                and fit["metrics"]["steps"] == 404
            )
            assert fit["recipe"]["parent"] == key(b) and name == neck
            assert fit["recipe"]["arm"] == "person"
            assert sha(fit_path(name).with_suffix(".npz")) == fit["checks"]
            recipe = "inherited" if name in FITS else "reduced"
            if recipe == "reduced":
                assert name == variant(b, seed, d)
                assert sha(fit_path(name)) == end["fits"][name]
        plan[name] = dict(
            key=config,
            backbone=b,
            condition=recipe,
            seed=seed,
            weight_digest=None if fit is None else fit["bank"],
            fit_sha=None if fit is None else sha(fit_path(name)),
        )
    # The user withdrew the second backbone after fitting. All original C6
    # profiles are retained, including every seed, with identical hashes.
    original = WORK / "models.json"
    if original.exists():
        assert plan == {
            n: row for n, row in read(original)["cases"].items() if row["backbone"] == 6
        }
    write(REGISTRY, dict(design=sha(PROTOCOL), rates=sha(BEST), cases=plan))
    return plan


def path(run):
    return model_path(run) / "model.json"


def qms(run):
    return model_path(run) / "runtime/models" / (run + ".qms")


def check_bundle(name, rec):
    from final06.runtime import verify_tree

    directory = model_path(name)
    folder = directory / "runtime"
    verify_tree(folder)
    x = read(path(name))
    assert x["key"] == rec["key"] and x["profile"] == name and x["model"] == "s16"
    assert x["manifest"] == sha(folder / "SHA256SUMS")
    assert x["qms"] == sha(qms(name)) and x["bytes"] == qms(name).stat().st_size
    assert x["reduction"]["removed_parameters"] == 60909
    assert x["raw"]["payload_sha256"] == x["reduction"]["source_sha256"]
    cfg = read(PROTOCOL)
    for n in rec["key"].split("_"):
        h = cfg["bank"][n] if n in cfg["bank"] else rec["weight_digest"]
        assert x["raw"]["bank_hashes"][n] == h
    if rec["seed"] is not None:
        assert read(fit_path(name))["replay"] == x["raw"]["payload_sha256"]
    if name == "c6ptq":
        assert x["qms"] == cfg["ptq_anchor"]
    assert sha(directory / "rom/s16-int16.bin") == cfg["rom"]["s16"]
    assert sha(directory / "rom/layout.json") == sha(ROM / "layout.json")
    assert sha(folder / "direct16.py") == sha(DEPLOY / "06-s16/direct16.py")
    return x


def package(name, rec, bank):
    from final06 import method_package
    from final06.runtime import verify_tree

    directory = model_path(name)
    if not path(name).is_file():
        print(current(), "pack", name, flush=True)
        source = DEPLOY / "06-s16"
        verify_tree(source)
        rom = directory / "rom"
        rom.mkdir(parents=True, exist_ok=True)
        for filename in ("layout.json", "s16-int16.bin"):
            out = rom / filename
            if not out.exists():
                with TemporaryDirectory(dir=rom) as tmp:
                    temp = Path(tmp) / filename
                    temp.write_bytes((ROM / filename).read_bytes())
                    temp.replace(out)
            assert sha(out) == sha(ROM / filename)
        original = method_package.s16_export

        def direct(raw, temp, report):
            files, spec, fixture, one = original(raw, temp, report)
            # Use exactly the checked signed-ROM inference scripts. The original
            # integer fixture is an independent expected output for this model.
            files = {p.name: p.read_bytes() for p in source.glob("*.py")}
            return files, spec, fixture, one

        with patch.object(method_package, "s16_export", direct):
            method_package.export_model(name, "s16", rec["key"], bank, directory)
    return check_bundle(name, rec)


def load_net(name, folder):
    from adaptive.stream_decode import recover
    from direct16 import bind
    from final06.protocol import SOURCE
    from infer import network

    for fn, blob in recover(qms(name).read_bytes()).items():
        assert Path(fn).name == fn
        (folder / fn).write_bytes(blob)
    idx = read(folder / "index.json")
    assert not idx["allow_tail"] and idx["release_or_addon_sha256"] == SOURCE["s16"][1]
    assert idx["payload_sha256"] == read(path(name))["reduction"]["sha256"]
    label, net = network(folder)
    assert label == "s16" and not net.unused
    return bind(net, model_path(name) / "rom")


def measure(data, name, view, x):
    import torch
    from adaptive.strict_div import coordinates
    from final06 import b1
    from head_plan import reference
    from infer import IntegersOnly
    from measure_head import ObservedFeatures
    from stepwise.design import COLUMNS

    class Capture(ObservedFeatures):
        def __call__(self, pixels, tasks):
            out = super().__call__(pixels, tasks)
            if "pose" in out:
                self.pred.append(out["pose"].contiguous().cpu().numpy().tobytes())
            return out

    dest = score_path(name, view)
    pred = WORK / "predictions" / (dest.stem + ".bin")
    if not dest.exists():
        print(current(), name, view, "scoring", flush=True)
        assert data.data == read(reference(view))["data"]
        with TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp)
            net = load_net(name, folder)
            head = net.head

            def hybrid(self, features, task):
                if task == "detect":
                    return b1.people(self, features, coordinates, development=True)
                return head(features, task)

            net.head = MethodType(hybrid, net)
            engine = Capture(mirror=False)
            assert view == "dev" and not engine.mirror
            engine.pred = []
            engine.attach(net, tuple(x["key"].split("_")[:2]), False)
            rgb = data.person[0][0][:1]
            with IntegersOnly() as guard:
                probe = net(rgb)
                assert all(t.dtype == torch.int16 for t in probe.values())
            assert guard.ops > 0
            result = data.score(engine, folder)
            assert engine.counts == {"detect": 384, "pose": 856}
            assert set(result["metrics"]) == set(COLUMNS)
            outputs = {k: v.hexdigest() for k, v in engine.hashes.items()}
            payload = b"".join(engine.pred)
            assert (
                len(payload) == 856 * 300 * 12 * 2
                and hashlib.sha256(payload).hexdigest() == outputs["pose"]
            )
            if name == "c6ptq":
                previous = read(PRIOR / "measurements" / ("vh6-" + view + ".json"))
                assert previous["outputs"] == outputs and previous["data"] == data.data
                assert previous["metrics"] == result["metrics"]
            pred.parent.mkdir(exist_ok=True)
            raw = folder / "pred.bin"
            raw.write_bytes(payload)
            raw.replace(pred)
            write(
                dest,
                dict(
                    run=name,
                    key=x["key"],
                    qms=x["qms"],
                    view=view,
                    data=data.data,
                    outputs=outputs,
                    integer_ops=guard.ops,
                    types=sorted(guard.types),
                    **result,
                ),
            )
            del net.head
    row = read(dest)
    assert row["qms"] == x["qms"] and row["view"] == view and row["data"] == data.data
    assert row["outputs"]["pose"] == sha(pred)
    print(
        current(),
        name,
        view,
        "AP",
        *(f"{row['metrics'][k]:.5f}" for k in ("person_AP", "ball_AP", "bat_AP")),
        flush=True,
    )


def main():
    import torch
    from adaptive.data import CrossDomain
    from stepwise.calibration import register
    from study27 import baseball

    plan = freeze()
    with baseball.locations(), torch.inference_mode():
        assert register() == sha(ORIGIN / "design.json")
        bank = weights(ALL)
        models = {}
        for name, rec in plan.items():
            models[name] = package(name, rec, bank)
            gc.collect()
            torch.cuda.empty_cache()
        data = CrossDomain()
        for view in VIEWS:
            for name in sorted(
                plan,
                key=lambda k: (
                    plan[k]["seed"] or 0,
                    plan[k]["condition"],
                    -plan[k]["backbone"],
                ),
            ):
                measure(data, name, view, models[name])
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["worker"]:
        worker(main)
    elif not sys.argv[1:]:
        plan = freeze()
        targets = [path(t) for t in plan] + [
            score_path(t, v) for v in VIEWS for t in plan
        ]
        run(WORK / "dev-jobs", targets, __file__)
    else:
        raise SystemExit("Run without arguments")
