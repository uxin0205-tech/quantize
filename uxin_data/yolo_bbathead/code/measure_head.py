"""Real integer head evaluation for both views on the unchanged development data."""

import gc
import hashlib
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from head_plan import (
    AP,
    CASES,
    CONTROL,
    ENGINE,
    ORIGIN,
    TRUNK,
    VIEWS,
    WORK,
    check_anchors,
    key,
    read,
    reference,
    result_path,
    sha,
)

sys.path.insert(0, str(ENGINE))
from adaptive.data import CrossDomain
from final06.protocol import write
from final06.s16_study import reduced
from fit_head import HeadBank, calibrate
from infer import IntegersOnly
from stepwise.calibration import register
from stepwise.design import COLUMNS
from stepwise.screen import SharedFeatures
from study27 import baseball
from study27.control import current


class ObservedFeatures(SharedFeatures):
    """Cache only identical integer trunk features. Re-run both heads for every policy."""

    def attach(self, net, key, cache):
        super().attach(net, key, cache)
        self.hashes = {k: hashlib.sha256() for k in ("detect", "pose")}
        self.counts = {"detect": 0, "pose": 0}

    def __call__(self, pixels, tasks):
        result = super().__call__(pixels, tasks)
        for k, t in result.items():
            assert t.dtype == torch.int16
            self.counts[k] += len(t)
            self.hashes[k].update(t.contiguous().cpu().numpy().tobytes())
        return result


@torch.inference_mode()
def score(data, bank, engine, name, view, *, output=None, prepare=None):
    config = key(name)
    anchor = read(reference(view))
    path = result_path(name, view) if output is None else output
    hashes = {m: bank.info(m)["sha256"] for m in set(config.split("_"))}
    if path.exists():
        row = read(path)
        assert (row["key"], row["view"], row["data"], row["bank_hashes"]) == (
            config,
            view,
            data.data,
            hashes,
        )
        return
    print(current(), "start", config, view, flush=True)
    start = time.monotonic()
    with TemporaryDirectory(dir=WORK) as folder:
        net, record, meta = reduced(bank, config, Path(folder))
        try:
            if prepare is not None:
                prepare(net)
            # Check the full trunk and both outputs on an actual image without cached activations.
            x = data.person[0][0][:1]
            with IntegersOnly() as guard:
                outputs = net(x.flip(3) if view == "mirror" else x)
            assert guard.ops and all(t.dtype == torch.int16 for t in outputs.values())
            engine.attach(net, TRUNK, True)
            result = data.score(engine, Path(folder))
        finally:
            engine.net = None
            del net.head
            del net
    assert record["bank_hashes"] == hashes
    assert engine.counts == {"detect": 384, "pose": 856}
    metrics = result["metrics"]
    assert set(metrics) == set(COLUMNS) and all(0 <= a <= 100 for a in metrics.values())
    assert metrics["person_AP"] == anchor["metrics"]["person_AP"]
    outputs = {k: h.hexdigest() for k, h in engine.hashes.items()}
    assert outputs["detect"] == anchor["outputs"]["detect"]
    if name == CONTROL:
        assert metrics == anchor["metrics"] and meta == anchor["one_class"]
        assert outputs == anchor["outputs"]
    write(
        path,
        dict(
            **record,
            view=view,
            data=data.data,
            one_class=meta,
            **result,
            outputs=outputs,
            images=engine.counts,
            integer_ops=guard.ops,
            types=sorted(guard.types),
        ),
    )
    print(
        current(),
        name,
        view,
        *(round(metrics[k], 5) for k in AP),
        round(time.monotonic() - start, 1),
        "s",
        flush=True,
    )


def measure():
    check_anchors()
    with baseball.locations():
        assert register() == sha(ORIGIN / "design.json")
        bank = HeadBank()
        calibrate(bank)
        gc.collect()
        torch.cuda.empty_cache()
        data = CrossDomain()
        for view in VIEWS:
            assert data.data == read(reference(view))["data"]
            engine = ObservedFeatures(view == "mirror")
            for name in CASES:
                score(data, bank, engine, name, view)
            del engine
            gc.collect()
            torch.cuda.empty_cache()
