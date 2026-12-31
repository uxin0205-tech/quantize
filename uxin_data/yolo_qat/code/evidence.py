"""Audit frozen recipes and package the training observations independently of AP."""

import csv
from pathlib import Path

import numpy as np
from config import (
    BACKBONES,
    CODE,
    FITS,
    PROTOCOL,
    PUB,
    RATES,
    SEEDS,
    WORK,
    design,
    fit_path,
    key,
    locked,
    read,
    sha,
    write,
)
from rates import BEST, CONTROL, FINISH, PILOT, PILOTS, initial_study, selected, variant


def publish(file, rows):
    assert rows and len(set(tuple(r) for r in rows)) == 1
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", encoding="utf-8-sig", newline="") as dst:
        out = csv.DictWriter(dst, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(file.name, len(rows), flush=True)


def training():
    assert sha(PROTOCOL) == locked()
    decision, rule = read(BEST), read(CONTROL)
    assert decision["protocol"] == sha(CONTROL) and rule["original"] == sha(PROTOCOL)
    assert rule["train"] == sha(CODE / "train.py")
    if initial_study():
        prior = WORK / "excluded/two-backbones/code/rates.py"
        if prior.exists():
            assert sha(prior) == rule["adapter"]
    else:
        assert rule["adapter"] == sha(CODE / "rates.py")
    assert sha(BEST) == read(FINISH)["selection"]
    optimum = decision["divisor"]
    assert optimum == min(
        rule["divisors"], key=lambda d: (decision["scores"][str(d)]["mean"], -d)
    )
    assert optimum == min(
        rule["divisors"], key=lambda d: (decision["scores"][str(d)]["C6"], -d)
    )
    settings = {n: (b, s, 1) for n, (b, s) in FITS.items()} | PILOTS | selected(optimum)
    curves, changes, rates = [], [], []
    baseline = {}
    evidence = {}
    for name, (b, s, d) in settings.items():
        record = read(fit_path(name))
        if name in PILOTS:
            assert decision["sources"][name] == sha(fit_path(name))
        if d == optimum:
            assert read(FINISH)["fits"][name] == sha(fit_path(name))
        r, m = record["recipe"], record["metrics"]
        assert r["arm"] == "person" and r["bits"] == 5 and r["seed"] == s
        assert r["protocol"] == sha(PROTOCOL) and r["script"] == rule["train"]
        assert (r["lr_weight"], r["lr_scale"]) == tuple(lr / d for lr in RATES)
        assert r["parent"] == key(b) and r["teacher"] == key(b, teacher=True)
        assert r["range"] == [-16, 15] and r["mask"] == [0.5, 0.5] and r["epochs"] == 4
        assert m["steps"] == 404 and len(m["history"]) == 4
        assert sum(v["codes"] for v in m["per_layer"].values()) == m["changed_codes"]
        assert (
            sum(v["multipliers"] for v in m["per_layer"].values())
            == m["changed_multipliers"]
        )
        assert len(m["per_layer"]) == 42
        assert sha(WORK / "bank" / name / "ints.npz") == record["bank"]
        archive = fit_path(name).with_suffix(".npz")
        assert sha(archive) == record["checks"]
        with np.load(archive, allow_pickle=False) as z:
            check = z["checks"]
        assert check.shape == (5, 64, 3) and np.isfinite(check).all()
        np.testing.assert_array_equal(check.mean(axis=1), m["holdout"])
        np.testing.assert_array_equal(baseline.setdefault(b, check[0]), check[0])
        head = dict(
            run=name,
            backbone=f"C{b}",
            divisor=d,
            seed=s,
            role="pilot_only"
            if d not in (1, optimum)
            else ("inherited" if d == 1 else "reduced"),
        )
        for epoch, (plain, person, rolled) in enumerate(m["holdout"]):
            step = 101 * epoch
            if epoch:
                h = m["history"][epoch - 1]
                assert (
                    h["epoch"] == epoch
                    and h["step"] == step
                    and h["check"] == [plain, person, rolled]
                )
            curves.append(
                dict(
                    **head,
                    epoch=epoch,
                    steps=step,
                    train_NMSE=m["history"][epoch - 1]["train"] if epoch else "",
                    plain_NMSE=plain,
                    person_NMSE=person,
                    rolled_NMSE=rolled,
                )
            )
        for layer, row in m["per_layer"].items():
            changes.append(dict(run=name, layer=layer, **row))
        before, after = m["holdout"][0][1], m["holdout"][-1][1]
        if s == PILOT and d != 1:
            assert after / before == decision["scores"][str(d)][f"C{b}"]
        rates.append(
            dict(
                **head,
                lr_weight=r["lr_weight"],
                lr_scale=r["lr_scale"],
                baseline_NMSE=before,
                final_NMSE=after,
                ratio=after / before,
                improved_images=int((check[-1, :, 1] < check[0, :, 1]).sum()),
                changed_codes=m["changed_codes"],
                code_pct=100 * m["changed_codes"] / 7416064,
                changed_multipliers=m["changed_multipliers"],
                multiplier_pct=100 * m["changed_multipliers"] / 110336,
            )
        )
        evidence[name] = dict(
            recipe=r,
            run=sha(fit_path(name)),
            checks=record["checks"],
            bank=record["bank"],
            raw=record["replay"],
        )
    assert len(settings) == 8 and set(baseline) == {6} == set(BACKBONES)
    assert set(evidence) == set(FITS) | set(PILOTS) | {
        variant(b, s, optimum) for b in BACKBONES for s in SEEDS
    }
    publish(PUB / "epochs.csv", curves)
    publish(PUB / "layers.csv", changes)
    publish(PUB / "rates.csv", rates)
    source = read(WORK / "images.json")
    decision["sources"] = {n: decision["sources"][n] for n in PILOTS}
    decision["scores"] = {
        k: {"C6": r["C6"], "original_mean": r["mean"]}
        for k, r in decision["scores"].items()
    }
    write(
        PUB / "training.json",
        dict(
            protocol=design(),
            evaluation="no-flip",
            active_backbone="C6",
            original_rate_plan_sha256=sha(CONTROL),
            active_rate_code_sha256=sha(CODE / "rates.py"),
            training_receipt_sha256=sha(PROTOCOL),
            split=source["checks"],
            images=sha(WORK / "images.json"),
            supplements=rule,
            selection=decision,
            accepted=sha(BEST),
            runs=evidence,
        ),
    )
    for b in BACKBONES:
        for d in [1, optimum]:
            rr = [r for r in rates if r["divisor"] == d and r["backbone"] == f"C{b}"]
            print(
                f"C{b} /{d}",
                "mean images improved",
                np.mean([r["improved_images"] for r in rr]),
                *(
                    round(float(np.mean([r[k] for r in rr])), 7)
                    for k in (
                        "baseline_NMSE",
                        "final_NMSE",
                        "ratio",
                        "code_pct",
                        "multiplier_pct",
                    )
                ),
            )


if __name__ == "__main__":
    assert __debug__ and Path(__file__).resolve().parent == CODE
    training()
