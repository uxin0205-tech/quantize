"""GPU codec checks against an independent CPU implementation and the original A8 graph."""

import os
import sys
from collections import Counter

import act_plan as p


def reference(x, g, b, wide):
    import numpy as np

    z = x.reshape(-1, g).astype(np.int64)
    top = 2 ** (b - 1) - 1
    step = np.maximum(1, (np.abs(z).max(axis=1, keepdims=True) + top - 1) // top)
    if not wide:
        step = np.minimum(step, 32767)
    q = np.rint(z / step).astype(np.int64)
    clips = int((np.abs(q) > top).sum())
    q = q.clip(-top, top)
    out = (q * step).clip(-(1 << 31), (1 << 31) - 1)
    return q.reshape(x.shape), step.ravel(), out.reshape(x.shape), clips


def rounding():
    import act_ops as aq
    import numpy as np
    import torch

    rng = np.random.default_rng(1229)
    runs = 0
    for b in p.BITS:
        for g in (1, 2, 4, 8, 16):
            a = rng.integers(-500000, 500000, size=(149, 16), dtype=np.int32)
            a[0] = 0
            a[1] = [-(1 << 31), (1 << 31) - 1] + [0] * 14
            a[2] = [1, 3, -1, -3, 5, 7, -5, -7] * 2
            a[2, g - 1 :: g] = 2 * ((1 << (b - 1)) - 1)
            z = torch.from_numpy(a).cuda()
            for wide in (False, True):
                counts = torch.zeros(5, device="cuda", dtype=torch.int64)
                q, s = aq.encode(z, g, b, counts, wide)
                y = aq.restore(q, s, g)
                cq, cs, cy, clip = reference(a, g, b, wide)
                np.testing.assert_array_equal(q.cpu().numpy(), cq)
                np.testing.assert_array_equal(s.cpu().numpy().ravel(), cs)
                np.testing.assert_array_equal(y.cpu().numpy(), cy)
                assert counts.tolist() == [
                    a.size,
                    1,
                    int((a != 0).sum()),
                    int(((a != 0) & (cq == 0)).sum()),
                    clip,
                ]
                runs += 1
    return runs


def execute(net, x, tag):
    if tag == "s16":
        from adaptive.strict_div import coordinates
        from final06 import b1

        features = net.trunk(x)
        return {
            "detect": b1.people(net, features, coordinates, development=True),
            "pose": net.head(features, "pose"),
        }
    return net(x)


def main():
    import act_ops as aq
    import torch
    from infer import IntegersOnly, digest, example

    scope = os.environ["ACT_PROBE"]
    data = {}
    with torch.inference_mode():
        if scope == "input":
            data["rounding"] = rounding()
            print("Checked", data["rounding"], "codec variants", flush=True)
        for tag in ("s16", "m04"):
            x = example(tag)
            data[tag] = {}
            original = p.load(tag)
            baseline = execute(original, x, tag)
            for name in p.conditions(scope):
                if scope == "uniform":
                    from boundaries import features

                    # When additional feature rounding is bypassed, the graphs
                    # must agree at every width, including the Joint4 reader.
                    plain, mapping = aq.install(p.load(tag), tag, "input" + name[-1])
                    ref = execute(plain, x, tag)
                    expected = p.read(p.WORK / "probe-input.json")[tag][
                        "input" + name[-1]
                    ]
                    assert digest(ref) == expected["digest"]
                    check = execute(features(plain, mapping, identity=True), x, tag)
                    for k in ref:
                        assert torch.equal(ref[k], check[k]), (tag, name, k)
                    print(tag, name, "identity verified", flush=True)
                net, aqmap = aq.install(p.load(tag), tag, name)
                with IntegersOnly() as guard:
                    actual = execute(net, x, tag)
                if name == "input8":
                    for key in baseline:
                        assert torch.equal(actual[key], baseline[key])
                if tag == "m04":
                    assert net.counts[:, 1].sum().item() == 847872
                else:
                    assert net.used == set(net.layers)
                sites = aqmap.report()
                counts = Counter((r["region"], r["kind"]) for r in sites)
                assert sum(r["kind"] == "input" for r in sites) == (
                    len(net.layers) - 1 if tag == "s16" else 63
                )
                assert {r["bits"] for r in sites} == {int(name[-1])}
                data[tag][name] = {
                    "ops": guard.ops,
                    "dtypes": sorted(guard.types),
                    "digest": digest(actual),
                    "sites": sites,
                }
                if scope == "uniform":
                    data[tag][name]["identity"] = digest(check)
                print(
                    tag,
                    name,
                    counts,
                    "clips",
                    sum(s["clipped"] for s in sites),
                    flush=True,
                )
    data["sources"] = p.sha(p.WORK / "sources.json")
    data["ops_sha256"] = p.sha(p.CODE / "act_ops.py")
    if scope == "uniform":
        data["features_sha256"] = p.sha(p.CODE / "boundaries.py")
    p.write(p.WORK / ("probe-" + scope + ".json"), data)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        scope = sys.argv[1]
        assert scope in p.SCOPES
        os.environ["ACT_PROBE"] = scope
    key = "probe-" + os.environ["ACT_PROBE"]
    p.queue(__file__, key, [p.WORK / (key + ".json")], main)
