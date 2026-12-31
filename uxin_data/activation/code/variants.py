"""Optional pose variants. Scale range and code width are independent controls."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import act_plan as p

PRE_NORM = tuple(
    "model.model.base.backbone.layers." + k
    for k in ("0.downsample.1", "1.downsample.1", "2.downsample.1.1")
)
CAL = p.WORK / "sensitivity"
DECISION = CAL / "selection.json"


def unique_sites(records):
    return [r for r in records if not r["site"].endswith(" [stored]")]


def sid(row):
    return row["kind"] + "/" + row["site"]


def inventory():
    rows = p.read(p.WORK / "probe-uniform.json")["m04"]["uniform8"]["sites"]
    records = unique_sites(rows)
    assert len(records) == len(set(map(sid, records))) == 157
    return records


@contextmanager
def width(policy, region, bits):
    default = policy.bits[region]
    policy.bits[region] = bits
    try:
        yield
    finally:
        policy.bits[region] = default


def compress(policy, region, key, x, g, kind="input", wide=False):
    from act_ops import Quantization

    b = 8 if kind + "/" + key in policy.promote else policy.bits[region]
    with width(policy, region, b):
        return Quantization.compress(policy, region, key, x, g, kind, wide)


def install(base, b, widen=False, promote=()):
    import act_ops
    import boundaries as graph
    import torch

    net, policy = act_ops.install(base, "m04", "uniform" + str(b))
    policy.promote = frozenset(promote)
    policy.compress = partial(compress, policy)
    policy.widen = widen
    consume = graph.product

    def product(layer, x):
        # The exact codes of a promoted producer also enter the next matrix.
        if (
            layer.policy is policy
            and isinstance(x, graph.Feature)
            and x.step is not None
            and x.g == layer.op.g
            and x.step.dtype == torch.int16
        ):
            with width(policy, layer.region, x.bits):
                return consume(layer, x)
        return consume(layer, x)

    class Pose(graph.FullPose):
        def save(self, region, key, x, *, wide=False):
            # These three results feed a norm only. Their extended steps are
            # never sent to a Product that would require signed INT16 steps.
            wide = wide or (self.aq.widen and key in PRE_NORM)
            stored = super().save(region, key, x, wide=wide)
            if "feature/" + key in self.aq.promote:
                stored.bits = 8
            return stored

        def __call__(self, rgb):
            if not self.aq.promote:
                return super().__call__(rgb)
            # The isolated GPU worker uses just one model at a time.
            with patch.object(graph, "product", product):
                return super().__call__(rgb)

    return Pose(net.net, policy, False), policy


def configure(policy, b, widen, promote):
    policy.widen = bool(widen)
    policy.promote = frozenset(promote)
    policy.bits = p.bits("m04", f"uniform{b}")
    policy.sites.clear()
    policy.reset()


def check(records, b, widen, promote=()):
    actual = {sid(r): r for r in unique_sites(records)}
    assert len(records) == 215 and len(actual) == 157
    assert sum(r["kind"] == "input" for r in records) == 63
    baseline = inventory()
    assert set(actual) == set(map(sid, baseline)) and set(promote) <= set(actual)
    for row in baseline:
        r = actual[sid(row)]
        assert r["group"] == row["group"]
        assert r["bits"] == (8 if sid(row) in promote else b)
        assert r["step_bits"] == (
            32 if widen and row["site"] in PRE_NORM else row["step_bits"]
        )
    return actual
