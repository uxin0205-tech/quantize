"""Additional YOLO S16 Backbone measurements. Run from a prepared research checkout."""

import fcntl
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[2] / ".work" / "quantize"
WORK = RUNTIME.parent / "backbone_ap"
sys.path.insert(0, str(RUNTIME))
from final06.protocol import read, sha, write
from study27.control import MAX_MB, MIB, current, require_idle, snapshot
from study27.control import OUT as PRIOR


def launch(phase):
    WORK.mkdir(exist_ok=True)
    with (PRIOR / "gpu.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_idle()
        env = dict(
            os.environ,
            DISABLE_PTXAS_OPT="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            MPLCONFIGDIR=str(WORK / "mpl"),
            YOLO_CONFIG_DIR=str(WORK / "ultralytics"),
        )
        with subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                str(Path(__file__).resolve()),
                phase,
                "worker",
            ],
            cwd=RUNTIME,
            env=env,
        ) as proc:
            print(current(), phase, "pid", proc.pid, flush=True)
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        s = snapshot()
                        write(
                            WORK / "status.json",
                            dict(last=current(), phase=phase, pid=proc.pid, **s),
                            mutable=True,
                        )
                        if s["free"] < 16384 or set(s["other"]) - {proc.pid}:
                            raise RuntimeError("GPU needed by another job")
                if proc.returncode:
                    raise SystemExit(proc.returncode)
                print(current(), "complete", phase, flush=True)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__" and len(sys.argv) == 2:
    launch(sys.argv[1])
    sys.exit(0)

import numpy as np
import torch
from adaptive import fit, full, grids
from adaptive.data import CrossDomain
from adaptive.dev import Features
from adaptive.feedback import refine
from bitstorage import decode_groups
from final06.s16_study import reduced
from region_fit import grid_options, int_scale, original
from stepwise.calibration import LocalBank, model_and_stats, put
from stepwise.design import BASE, COLUMNS, OUT, SEED
from study27 import baseball, calibrate
from weight_grid import span


def inputs(bank, named, stats):
    for key, z in bank.matrices.items():
        if z != "backbone":
            continue
        name = bank.entries[key]["name"]
        w = named[name].detach().float().contiguous()
        x = w.view(-1, span(w, name, "s16"))
        views, g = stats.gather(key)
        H, mu = fit.mix(views, "mixed", name[:-6] + "bias" in named)
        e = grids.original_shape(
            H.diagonal(dim1=1, dim2=2)[:, None, :].expand(
                -1, x.shape[0] // H.shape[0], -1
            ),
            g,
            H.shape[0] // g,
        )
        assert e.shape == x.shape
        yield key, name, w, x, e, mu, g


def optimize(qat, spec, x, energy, init, snap):
    """The same 24-step, frozen-weight scale fit as region_fit.grid_options."""
    best, q, m, s = snap(init)
    first = best.sum().item()
    quant = qat.TrainableWeightFakeQuantizer(
        spec, initial_scales=init.clamp_min(2e-8)
    ).to(x.device)
    quant.set_blend_ratio(1.0)
    opt = torch.optim.Adam([quant.scale_parameter], lr=0.025, eps=1e-12)
    norm = (x.square() * energy).sum(1, keepdim=True).clamp_min(1e-16)
    for _ in range(24):
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = (
                ((quant(x) - x).square() * energy).sum(1, keepdim=True) / norm
            ).sum()
            loss.backward()
        opt.step()
        err, a, b, c = snap(quant.scale.detach())
        ok = err < best
        q, m, s = [torch.where(ok, y, z) for y, z in ((a, q), (b, m), (c, s))]
        best = torch.minimum(err, best)
    assert torch.isfinite(best).all() and best.sum().item() <= first + 1e-5
    return q, m, s, {"initial_sse": first, "final_sse": best.sum().item()}


def save(bank, method, bits, store, diag, **recipe):
    meta = bank.save(
        method,
        bits,
        store[method],
        dict(seed=SEED, source=sha(OUT / "design.json"), **recipe),
        diag[method],
        ["backbone"],
    )
    print(current(), "calibrated", method, meta["sha256"][:12], flush=True)


def compare_prior(old, method, arrays):
    original_data = old.data("v" + method)
    assert len(arrays) == 106
    for k, v in arrays.items():
        assert set(v) == set(original_data[k]) and all(
            np.array_equal(a, original_data[k][f]) for f, a in v.items()
        ), (method, k)
    print("Matched original", method, "including biases", len(arrays))


@torch.no_grad()
def lsq(bank, old, named, stats):
    fmt, qat, sd = original()
    store, diag = defaultdict(dict), defaultdict(dict)
    for key, name, w, x, e, mu, g in inputs(bank, named, stats):
        for b in [5, 6, 7]:
            _, (_, _, shift, _), _ = next(grid_options(fmt, qat, sd, x, e, b, 24))
            spec = fmt.UniformWeightSpec(b)
            init = fmt._quantize_weight(x, spec).scales.detach().clone()
            init = torch.where(x.abs().amax(1) > 0, init, torch.full_like(init, 2e-8))

            def snap(scale, shift=shift, x=x, spec=spec, e=e):
                m, s = int_scale(scale.reshape(-1, 1), shift)
                q = (x / s).round().clamp(spec.qmin, spec.qmax)
                return ((x - q * s).square() * e).sum(1, keepdim=True), q.char(), m, s

            q, m, s, info = optimize(qat, spec, x, e, init, snap)
            fields = grids.encode(q, m.reshape(-1), shift, w, b)
            put(
                bank,
                named,
                key,
                name,
                "blsq" + str(b),
                fields,
                (q * s).view_as(w),
                mu,
                g,
                store,
                diag,
                info,
            )
    compare_prior(old, "lsq5", store["blsq5"])
    for b in [6, 7]:
        method = "blsq" + str(b)
        if not (bank.store / method).exists():
            save(bank, method, b, store, diag, steps=24)


@torch.no_grad()
def ternary(model, bank, old, named, stats):
    # Shortlist the strongest of the five existing ternary choices. Include the
    # project's supplementary cross-group version in the same 3-bit representation.
    rows = read(OUT / "decisions/free-1.json")["ranking"]
    assert (
        min(
            (
                r
                for r in rows
                if r["method"] in ("exact", "paper", "group", "filter", "aware")
            ),
            key=lambda r: r["score"],
        )["method"]
        == "aware"
    )
    src = old.data("vaware")
    store, diag = defaultdict(dict), defaultdict(dict)
    method = "baware3"
    for k, z in bank.owners.items():
        if z != "backbone" or k not in src:
            continue
        f = src[k]
        if k not in bank.matrices:
            store[method][k] = f
            continue
        w = named[bank.entries[k]["name"]]
        q, s, shift = grids.decode(f, w)
        m = torch.from_numpy(f["mult"])
        encoded = grids.encode(q.char(), m, shift, w, 3)
        decoded = decode_groups(encoded, w.numel())
        assert np.isin(decoded["grid"], [-1, 0, 1]).all() and np.array_equal(
            decoded["grid"], q.cpu().numpy()
        )
        store[method][k] = encoded
    if not (bank.store / method).exists():
        save(bank, method, 3, store, diag, parent="vaware")
    if (bank.store / "btrif3").exists():
        return
    with calibrate.isolated("correct"):
        items, proof = full.inputs_manifest(128, SEED)
    assert stats.report["input_hash"] == proof["image_digest"]
    raw = full.collect(model, bank, items, SEED)
    for key, name, w, x, e, mu, g in inputs(bank, named, stats):
        block = raw.pop(name)
        assert block[2] == 18432 and block[3] == g
        H, mu = full.profile(block, 0.5, name[:-6] + "bias" in named, x.shape[1])
        q0, s0, shift = grids.decode(src[key], w)
        q, m, s, expo, info = refine(
            w, q0, s0, shift, H, 2, np.array([-1, 0, 0, 1], dtype=np.int8)
        )
        assert q.abs().max() <= 1
        f = grids.encode(q, m, expo, w, 3)
        put(
            bank,
            named,
            key,
            name,
            "btrif3",
            f,
            (q * s).view_as(w),
            mu,
            g,
            store,
            diag,
            info,
        )
    save(bank, "btrif3", 3, store, diag, parent="vaware", cross_group=True)


@torch.inference_mode()
def evaluate(bank, methods, prepare=None):
    data = CrossDomain()
    assert data.data == read(OUT / "dev" / (BASE + ".json"))["data"]
    for method in methods:
        for view in ["dev", "mirror"] if method in ("baware3", "btrif3") else ["dev"]:
            path = WORK / (method + "-" + view + ".json")
            if path.exists():
                previous = read(path)
                assert (
                    previous["bank_hashes"][method] == bank.info(method)["sha256"]
                    and previous["data"] == data.data
                )
                continue
            start = time.monotonic()
            print(current(), "start", method, view, flush=True)
            with TemporaryDirectory(dir=WORK) as tmp:
                folder = Path(tmp)
                net, record, meta = reduced(bank, method + "_w8_w8_w8", folder)
                if prepare:
                    prepare(net, method, bank)
                engine = Features(view == "mirror")
                engine.attach(net, (method, "w8"), False)
                result = data.score(engine, folder)
                del net.head
                del engine, net
            metrics = result["metrics"]
            assert set(metrics) == set(COLUMNS) and all(
                0 <= v <= 100 for v in metrics.values()
            )
            if method == "baware3":
                assert metrics == read(OUT / view / "aware_w8_w8_w8.json")["metrics"]
            row = dict(**record, view=view, data=data.data, one_class=meta, **result)
            write(path, row)
            print(
                current(),
                "AP",
                method,
                view,
                *(round(metrics[s + "_AP"], 5) for s in ["person", "ball", "bat"]),
                round(time.monotonic() - start, 1),
                "sec",
                flush=True,
            )


if __name__ == "__main__":
    phase = sys.argv[1]
    assert phase in ("primary", "dyadic")
    free, total = torch.cuda.mem_get_info()
    assert (
        free > (MAX_MB + 16384) * MIB
        and torch.cuda.memory.get_allocator_backend() == "native"
    )
    torch.cuda.set_per_process_memory_fraction(MAX_MB * MIB / total)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with baseball.locations():
        bank = LocalBank()
        bank.store = WORK / "bank"
        bank.store.mkdir(exist_ok=True)
        old = LocalBank()
        model, stats = model_and_stats(bank)
        named = dict(model.named_parameters())
        if phase == "primary":
            if not all((bank.store / name).is_dir() for name in ("blsq6", "blsq7")):
                lsq(bank, old, named, stats)
            ternary(model, bank, old, named, stats)
            methods = ["blsq7", "blsq6", "baware3", "btrif3"]
            prepare = None
        else:
            from dyadic import dyadic, prepare

            methods = dyadic(bank, old, named, stats)
        del named, model, stats, old
        torch.cuda.empty_cache()
        evaluate(bank, methods, prepare)
        print(current(), "Peak MiB", torch.cuda.max_memory_reserved() // MIB)
