"""Supplement: check-loss checkpoint selection for Joint QAT on the first three regions.

The original 18 comparisons always use epoch 8. This process owns a separate
model bank, predictions and deployment directory and only evaluates C6 PTQ.
"""

import gc
import os
import sys

import design as d
import numpy as np

MAIN = d.WORK
CHECK = MAIN / "early"
OUTPUT = d.DEST / "early"
DET = "c6ptq"
EXTRA = {f"early{seed}": ("bst", "j", seed) for seed in d.SEEDS}


def design():
    chosen = {}
    for seed in d.SEEDS:
        key = f"bstj{seed}"
        file = MAIN / "fits" / (key + ".json")
        trial = d.read(file)
        ep = min(range(1, 9), key=lambda i: trial["history"][i]["objective"])
        chosen[key] = {
            "epoch": ep,
            "receipt": d.sha(file),
            "lr": trial["recipe"]["rates"],
        }
    return {
        "base": d.sha(MAIN / "protocol.json"),
        "detector": DET,
        "source": "bstj",
        "seeds": chosen,
        "criterion": "minimum training-split check objective among epochs 1-8 for each seed; same initial state and LR schedule; supplementary only",
    }


def isolate():
    # Set the independent context before importing the shared execution modules.
    # This entry point runs in its own process. The main protocol stays immutable.
    # Legacy YOLO utilities have modules named train and measure, too.
    sys.path.insert(0, str(d.CODE))
    d.WORK = CHECK
    d.DEST = OUTPUT
    d.TRAIN = EXTRA
    d.RUNS = tuple(EXTRA)
    d.DETECTORS = (DET,)


def replay(name, source):
    """Replay a prefix of the exact trajectory, first checking every saved metric."""
    import torch
    import train
    from infer import network
    from mixed import Student

    scope, arm, seed = EXTRA[name]
    cfg = d.read(CHECK / "design.json")["seeds"][source]
    old = d.read(MAIN / "fits" / (source + ".json"))
    assert cfg["lr"] == old["recipe"]["rates"] and old["recipe"]["steps"] == 392
    bank = d.bank()
    x, target, tr, check = train.data(bank, seed, False)
    probe = x[torch.cat((tr[:4], check[:4]))]
    torch.manual_seed(seed)
    net = network(d.MODEL)[1]
    with torch.no_grad():
        ref = net(probe)
    model = Student(bank, net, scope, arm)
    train.same(ref, train.verify(model, probe))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    params = [model.params_w, model.params_s]
    opt = torch.optim.Adam(
        [{"params": p, "lr": v} for p, v in zip(params, cfg["lr"], strict=True)],
        eps=1e-10,
        foreach=False,
    )
    trace = [train.validate(model, x, target, check)]
    assert trace[0] == old["history"][0]
    steps = 0
    for epoch in range(cfg["epoch"]):
        order = tr[torch.randperm(len(tr), device="cuda", generator=gen)]
        for group, rate in zip(opt.param_groups, cfg["lr"], strict=True):
            group["lr"] = rate * (1 - 0.85 * epoch / d.EPOCHS)
        for idx in order.split(d.BATCH):
            opt.zero_grad(set_to_none=True)
            objective, _, _ = model.objective(x, target, idx, check=steps == 0)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.params, 1.0, error_if_nonfinite=True)
            opt.step()
            model.clamp_steps()
            steps += 1
        trace.append(train.validate(model, x, target, check))
        print(name, epoch + 1, steps, trace[-1], flush=True)
        assert trace[-1] == old["history"][epoch + 1], "Different replay trajectory"
    assert steps == 49 * cfg["epoch"]
    recipe = {
        **old["recipe"],
        "name": name,
        "source_run": source,
        "steps": steps,
        "checkpoint": cfg["epoch"],
        "supplement": d.sha(CHECK / "design.json"),
    }
    record, changes = train.export(bank, model, name, probe, recipe)
    assert record["policy"]["readout"] == "n7"
    d.write(
        CHECK / "fits" / (name + ".json"),
        {
            "recipe": recipe,
            "history": trace,
            "model": record,
            "changes": changes,
            "scans": model.safety(),
        },
    )


def produce():
    import evaluate
    import pack_pose
    import torch

    for name, (_, _, seed) in EXTRA.items():
        if not (CHECK / "fits" / (name + ".json")).exists():
            replay(name, f"bstj{seed}")
            gc.collect()
            torch.cuda.empty_cache()
    evaluate.evaluate("bst")
    torch.cuda.empty_cache()
    pack_pose.encode(EXTRA)
    pack_pose.build()


def verify():
    import verify_qms

    verify_qms.check()


def scores(root, n):
    base = root / DET
    row = d.read(base / "results" / (n + ".json"))
    assert row["audit"]["model"]["policy"]["readout"] == "n7"
    assert row["inputs_sha256"] == d.sha(MAIN / DET / "inputs.json")
    assert row["boxes"] == 11008 and row["images"] == 5000
    path = base / "auxiliary" / row["samples"]
    assert d.sha(path) == row["samples_sha256"] and path.name.endswith(
        "-1213-10000.npy"
    )
    return row["result"], np.load(path)


def report():
    from collect_results import ci
    from measure import measure

    ptq, ref = scores(MAIN, "ptq")
    lines = []
    control = []
    trial = []
    for n, (_, _, seed) in EXTRA.items():
        source = f"bstj{seed}"
        if not (CHECK / DET / "results" / (n + ".json")).exists():
            measure(DET, n)
        old, base = scores(MAIN, source)
        chosen, draw = scores(CHECK, n)
        control.append(base)
        trial.append(draw)
        model = d.read(CHECK / "fits" / (n + ".json"))
        original = d.read(MAIN / "fits" / (source + ".json"))
        ep = model["recipe"]["checkpoint"]
        assert model["history"] == original["history"][: ep + 1]
        assert ep == d.read(CHECK / "design.json")["seeds"][source]["epoch"]
        assert (
            d.model_record(n)
            == d.read(CHECK / DET / "results" / (n + ".json"))["audit"]["model"]
        )
        lines.append(
            {
                "detector": DET,
                "pose": n,
                "seed": seed,
                "source": source,
                "epoch": ep,
                "updates": 49 * ep,
                "check_final": original["history"][-1]["objective"],
                "check_selected": model["history"][-1]["objective"],
                "PTQ_AP": ptq["AP"],
                "final_AP": old["AP"],
                **{
                    k: chosen[k]
                    for k in ("AP", "AP50", "AP75", "wrists", "elbows", "arms")
                },
                "delta_final": chosen["AP"] - old["AP"],
                **ci("delta_final", draw - base),
                "delta_ptq": chosen["AP"] - ptq["AP"],
                **ci("delta_ptq", draw - ref),
            }
        )
    d.table(OUTPUT / "results.csv", lines)
    sel = np.mean(trial, axis=0)
    summary = {
        k: float(np.mean([r[k] for r in lines]))
        for k in (
            "PTQ_AP",
            "final_AP",
            "AP",
            "AP50",
            "AP75",
            "wrists",
            "elbows",
            "arms",
            "delta_final",
            "delta_ptq",
        )
    }
    summary.update(ci("delta_final", sel - np.mean(control, axis=0)))
    summary.update(ci("delta_ptq", sel - ref))
    summary.update(design=design(), verified_replay=True, seeds=len(lines), images=5000)
    d.write(OUTPUT / "summary.json", summary, mutable=True)
    print({k: round(v, 5) for k, v in summary.items() if isinstance(v, float)})


if __name__ == "__main__":
    assert __debug__
    d.write(CHECK / "design.json", design())
    isolate()
    if sys.argv[1:] != ["worker"]:
        mode = sys.argv.pop(1)
        if mode == "report":
            assert not os.environ.get("CUDA_VISIBLE_DEVICES")
            report()
            raise SystemExit
        os.environ["M04_EARLY"] = mode
    mode = os.environ["M04_EARLY"]
    if mode == "train":
        d.queue(__file__, CHECK / "training", [CHECK / "bundled.json"], produce)
    elif mode == "verify":
        d.queue(__file__, CHECK / "verify", [CHECK / "package_checks.json"], verify)
    else:
        raise ValueError("Expected train, verify or report")
