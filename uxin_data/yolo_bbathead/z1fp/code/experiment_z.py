"""Matched C/H head comparisons with the original Z1FP focus calibration."""

import gc
import hashlib
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from setup_study import (
    BINS,
    BRANCHES,
    CASES,
    ENGINE,
    ORIGIN,
    OUT,
    PAIRS,
    PARENTS,
    SEED,
    VIEWS,
    N,
    check_anchors,
    inputs,
    jobs,
    key,
    read,
    result,
    sha,
)

# isort: split
from final06.protocol import write
from run import run, worker
from study27.control import current


def head_bank():
    from fit_head import HeadBank

    class Bank(HeadBank):
        def __init__(self):
            super().__init__()
            self.store = OUT / "bank"
            self.store.mkdir(exist_ok=True)

        @contextmanager
        def lookup(self, name):
            if name in PAIRS or name in BRANCHES:
                yield
            else:
                with super().lookup(name):
                    yield

    return Bank()


def study():
    import torch
    from adaptive import grids, restore
    from direct16 import bind
    from infer import network
    from region_layout import source
    from stepwise.calibration import register
    from study27 import baseball
    from weight_grid import encode_adaptive

    class TeacherCache:
        """Reuse W8 logits only when the input pixels, shape and requested heads coincide."""

        def __init__(self):
            _, net = network(source("s16"))
            self.capture = restore.Capture(bind(net, BINS), False)
            self.predictions = {}

        def __call__(self, pixels, tasks):
            token = (
                tuple(pixels.shape),
                tasks,
                hashlib.sha256(pixels.contiguous().cpu().numpy()).digest(),
            )
            if token not in self.predictions:
                output = self.capture(pixels, tasks)
                self.predictions[token] = {k: x.cpu() for k, x in output.items()}
                return output
            return {k: x.to(pixels.device) for k, x in self.predictions[token].items()}

    def fit(bank, name, teacher, items, manifest):
        _, bits, parent = PAIRS[name]
        config = key(parent)
        view, fraction, bias_only, cls_only = restore.OPTIONS["f"]
        assert (view, fraction, bias_only, cls_only) == ("focus", 0.7, False, False)
        recipe = dict(
            images=manifest["image_digest"],
            seed=SEED,
            n=N,
            teacher="w8",
            student=config,
            parent=parent,
            option="f",
            view=view,
            fraction=fraction,
            bias_only=bias_only,
            cls_only=cls_only,
            parent_hashes={p: bank.info(p)["sha256"] for p in config.split("_")},
            rom=sha(BINS / "s16-int16.bin"),
            solver=sha(ENGINE / "adaptive/restore.py"),
        )
        assert bank.info(parent)["bits"] == bits
        if (bank.store / name).exists():
            assert bank.info(name)["recipe"] == recipe
            bank.data(name)
            return
        print(current(), "Calibrating", name, config, flush=True)
        with TemporaryDirectory(dir=OUT) as temp:
            path = Path(temp) / "student"
            bank.export(config, path)
            bank.verify_file(config, path)
            _, net = network(path)
            student = restore.Capture(bind(net, BINS), True)
            try:
                moments = restore.gather(teacher, student, items, {view})
            finally:
                student.close()
            del student, net
        parts = bank.components(config)
        owned = {k: parts[k] for k, z in bank.owners.items() if z == "pose"}
        diagnostics = {}
        for task, layer, _, kind in restore.layers():
            if task != "pose":
                continue
            full = "graph.model." + layer
            k = bank.names[full + ".weight"]
            shape = bank.entries[k]["shape"]
            q0, s0, shift = grids.decode(parts[k], torch.empty(shape, device="cuda"))
            w = (q0 * s0).reshape(shape)
            bname = full + ".bias"
            bk, b = restore.bias_of(bank, parts, bname)
            assert bk in owned and k in owned
            stats = moments.resolve((view, layer), shape[1])
            fields, b, info = restore.solve(
                w,
                b,
                q0,
                s0,
                shift,
                stats,
                bits,
                parts[k].get("alphabet"),
                fraction,
                bias_only,
            )
            owned[k] = fields
            bias, _ = encode_adaptive(b, bname, "s16", permit_tail=False)
            owned[bk] = {x: y for x, y in bias.items() if x != "tail"}
            diagnostics[full] = dict(info, branch=kind)
        assert len(diagnostics) == 9
        bank.save(name, bits, owned, recipe, diagnostics, ["pose"])
        print(
            current(),
            name,
            "changed",
            sum(d["changed"] for d in diagnostics.values()),
            flush=True,
        )

    def start():
        check_anchors()
        assert register() == sha(ORIGIN / "design.json")
        bank = head_bank()
        split = read(OUT / "splits.json")
        items, manifest = inputs()
        assert all(
            split[k] == manifest[k] for k in ("image_digest", "label_digest", "seed")
        )
        assert split["design"] == sha(ORIGIN / "design.json")
        torch.manual_seed(SEED)
        teacher = TeacherCache()
        try:
            for name in PAIRS:
                fit(bank, name, teacher, items, manifest)
        finally:
            teacher.capture.close()
        del teacher, items
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(bank, CASES)

    with baseball.locations(), torch.inference_mode():
        start()


def evaluate(bank, cases):
    import torch
    from adaptive.data import CrossDomain
    from direct16 import bind
    from head_plan import reference, result_path
    from measure_head import ObservedFeatures, score

    class Recorded(ObservedFeatures):
        """Save matched integer predictions for paired analysis without rerunning the GPU."""

        def attach(self, net, key, cache):
            super().attach(net, key, cache)
            self.pred = []

        def __call__(self, pixels, tasks):
            output = super().__call__(pixels, tasks)
            if "pose" in output:
                self.pred.append(output["pose"].contiguous().cpu().numpy().tobytes())
            return output

    data = CrossDomain()
    for view in VIEWS:
        assert data.data == read(reference(view))["data"]
        engine = Recorded(view == "mirror")
        for name in cases:
            dest = result(name, view)
            pred = OUT / "predictions" / (dest.stem + ".bin")
            if not dest.exists() or not pred.exists():
                with TemporaryDirectory(dir=OUT) as tmp:
                    stage = Path(tmp) / "score.json"
                    score(
                        data,
                        bank,
                        engine,
                        name,
                        view,
                        output=stage,
                        prepare=lambda net: bind(net, BINS),
                    )
                    row = read(stage)
                    raw = b"".join(engine.pred)
                    assert len(raw) == 856 * 300 * 12 * 2
                    assert hashlib.sha256(raw).hexdigest() == row["outputs"]["pose"]
                    if name in PARENTS:
                        old = read(result_path(name, view))
                        assert all(
                            old[k] == row[k]
                            for k in (
                                "outputs",
                                "metrics",
                                "bank_hashes",
                                "one_class",
                                "data",
                            )
                        )
                    pred.parent.mkdir(exist_ok=True)
                    p = Path(tmp) / "pred.bin"
                    p.write_bytes(raw)
                    p.replace(pred)
                    write(dest, row)
            assert sha(pred) == read(dest)["outputs"]["pose"]
        del engine
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Experiment verification requires assertions")
    if sys.argv[1:] == ["worker"]:
        worker(study)
    elif not sys.argv[1:]:
        run(OUT, jobs(), __file__)
    else:
        raise SystemExit("Run without arguments")
