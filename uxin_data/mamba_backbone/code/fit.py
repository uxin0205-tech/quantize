"""Complete the 6b and 7b LSQ and B banks, checking both against archived 5b."""

from collections import defaultdict

from plan import NEW, WORK, bank, gpu_queue


def compare(source, method, values):
    import numpy as np

    old = source.data(method)
    required = {k for k in old if source.owners[k] == "backbone"}
    assert required == set(values)
    for k, fields in values.items():
        assert old[k].keys() == fields.keys(), (method, k)
        for name, value in fields.items():
            np.testing.assert_array_equal(
                old[k][name], value, err_msg=f"{method} {k} {name}"
            )
    print(
        "Matched", method, len(values), "Backbone tensors, including biases", flush=True
    )
    return source.info(method)["sha256"]


def lsq(fmt, qat, w, width, energy, bits):
    import torch
    from measure import optimize
    from region_fit import int_scale, scale_shift

    # The same 24-step weighted fit as region_fit.grid_options, extended to 6/7b.
    x = w.reshape(-1, width)
    energy = energy.expand_as(w).reshape_as(x).contiguous()
    spec = fmt.UniformWeightSpec(bits)
    init = fmt._quantize_weight(x, spec).scales.detach().clone()
    init = torch.where(x.abs().amax(1) > 0, init, torch.full_like(init, 2e-8))
    shift = scale_shift(init)

    def snap(scale):
        m, s = int_scale(scale.reshape(-1, 1), shift)
        q = (x / s).round().clamp(spec.qmin, spec.qmax)
        return ((x - q * s).square() * energy).sum(1, keepdim=True), q.char(), m, s

    q, m, s, info = optimize(qat, spec, x, energy, init, snap)
    return q, m, s, shift, info


def calibrate():
    import torch
    from adaptive.feedback import centered, refine
    from adaptive.fit import correct_bias
    from adaptive.grids import decode, encode
    from adaptive.m04_fit import Moments, block_diagonal, mixture
    from adaptive.m04_lsq import learn
    from archive import setup_env
    from calibrate import channels, measure
    from final06.protocol import sha, write
    from pack_model import materialize_m04, release
    from region_fit import LEGACY, original
    from weight_grid import encode_adaptive, span

    setup_env("m04")
    torch.manual_seed(1219)
    source = bank()
    meta = source.origin.meta
    assert all(sha(LEGACY / k) == v for k, v in meta["reference_sha256"].items())
    assert meta["steps"] == 24 and meta["adam_lr"] == 0.025
    fmt, qat, _ = original()
    net, digest, _ = release("m04")
    assert digest == meta["source_sha256"]
    materialize_m04(net)
    samples, calib = measure(net, "m04", 128, seed=1219, scan_inputs=True)
    assert calib == meta["calibration"]
    energy, means = channels(net, samples)
    del samples
    named = dict(net.named_parameters())
    moments = Moments(source, 1220)
    training = {k: v["sha256"] for k, v in moments.meta["data"].items()}
    assert training == source.info("b5")["recipe"]["data"]
    values, logs = defaultdict(dict), defaultdict(dict)
    for k, zone in source.matrices.items():
        if zone != "backbone":
            continue
        name = source.entries[k]["name"]
        bias = name[:-6] + "bias"
        w = named[name].detach().float().contiguous()
        d = span(w, name, "m04")
        raw, mu = mixture(moments.gather(k), "flat")
        H = centered(raw, mu, d, bias in named)
        tiles = block_diagonal(H, d)
        for bits in (5, 6, 7):
            method = f"lsq{bits}"
            q, m, s, shift, log = lsq(fmt, qat, w, d, energy[name], bits)
            values[method][k] = encode(q, m, shift, w, bits)
            logs[method][name] = log
            if name in means:
                delta = ((w - (q * s).view_as(w)) * means[name]).flatten(1).sum(1)
                fields, _ = encode_adaptive(
                    named[bias].detach() + delta, bias, "m04", permit_tail=False
                )
                values[method][source.names[bias]] = {
                    j: a for j, a in fields.items() if j != "tail"
                }

            method = f"b{bits}"
            start = decode(source.data(f"w{bits}")[k], w)
            q, _, s, shift, log = learn(fmt, qat, w, start, tiles, len(raw), bits, 24)
            q, m, s, shift, extra = refine(w, q, s, shift, H, bits)
            values[method][k] = encode(q, m, shift, w, bits)
            logs[method][name] = {"fit": log, "feedback": extra}
            if bias in named:
                key, fields = correct_bias(
                    source,
                    name,
                    named,
                    w - (q * s).view_as(w),
                    mu.reshape(-1, d),
                    len(raw),
                    "m04",
                )
                values[method][key] = fields
        print(len(logs["b7"]), "/ 17", name, flush=True)

    audit = {m: compare(source, m, values[m]) for m in ("lsq5", "b5")}
    for m in NEW:
        recipe = (
            dict(source.info("b5")["recipe"])
            if m.startswith("b")
            else {
                "source": "region_fit",
                "steps": 24,
                "lr": 0.025,
                "calibration": calib,
            }
        )
        if (WORK / "bank" / m).exists():
            compare(source, m, values[m])
        else:
            source.save_backbone(m, values[m], recipe, logs[m])
        audit[m] = source.info(m)["sha256"]
    write(
        WORK / "fit.json",
        {"model": digest, "checked": audit, "moments": training, "calibration": calib},
    )


def fit():
    import torch

    with torch.no_grad():
        calibrate()


if __name__ == "__main__":
    gpu_queue(fit, [WORK / "fit.json"])
