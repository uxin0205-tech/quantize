"""Nominate M04 by development AP and seal the second-split decision before COCO."""

import argparse

from region_layout import read

from .data import digest
from .dev import BASE, Session
from .m04_data import TAG, receipt
from .m04_search import PREVIOUS, TIER, allowed, rank
from .selection import controls, freeze, validated, verify_ledgers, widths
from .storage import Costs

EXTRA = {
    "4448": [
        "_".join([m + "4"] * 3 + ["w8"]) for m in ("w", "lsq", "c", "b", "n", "t", "f")
    ],
    "scan": [f"t4_{m}4_t4_w8" for m in "uds"]
    + [
        "t4_t4_z1i_w8",
        "w3_w3_w3_w8",
        "c3_c3_c3_w8",
        "t8g3_t8g3_t8g3_w8",
        "t3_t3_t3_lt0v",
        "t3_t3_t3_lt0d",
        "t3_t3_tb0v_w8",
        "t3_t3_tb0m_w8",
        *(f"t3_ss0{m}_t3_w8" for m in "cdjlo"),
        *(f"qa0{m}b_qa0{m}s_qa0{m}t_w8" for m in "vmr"),
        *(f"qb0{m}b_qb0{m}s_qb0{m}t_w8" for m in "pv"),
        "t4_t3_t5_w8",
        "t4_ss2c_t5_w8",
        "t4_ss2d_t5_w8",
        "qc0vb_qc0vs_qc0vt_w8",
        "qc1vb_qc1vs_qc1vt_w8",
    ],
    "attention": ["t4_t4_q4_w8", *(f"t3_t3_{m}3_w8" for m in "tfrqi")],
}


def cap(bank, method):
    chain = set()
    while method:
        if method in chain:
            raise ValueError("Circular parent")
        chain.add(method)
        recipe = bank.info(method).get("recipe", {})
        if "group_cap" in recipe:
            return recipe["group_cap"]
        method = recipe.get("parent")
    return None


def matched(bank, key, code):
    result = []
    for method, bit in zip(key.split("_"), widths(bank, key), strict=True):
        limit = cap(bank, method)
        group = str(limit) + "g" if limit is not None else ""
        ctrl = "w8" if bit == 8 else f"{code}{group}{bit}"
        if cap(bank, ctrl) != limit:
            raise ValueError(("Group control", key, ctrl))
        result.append(ctrl)
    return "_".join(result)


def nominees(bank, data, cost, tier):
    pool = sorted(
        (
            key
            for key, v in data.items()
            if not v["saturations"] and allowed(bank, cost, key, tier)
        ),
        key=lambda k: rank(data, k),
    )
    by_payload = {}
    for key in pool:
        by_payload.setdefault(data[key]["payload_sha256"], key)
    unique = list(by_payload.values())
    by_width = {}
    for key in unique:
        by_width.setdefault(widths(bank, key), key)
    if len(unique) < 12 or len(by_width) < 5:
        raise ValueError("Insufficient exploration of capacity tier")
    return list(dict.fromkeys(unique[:12] + list(by_width.values())[:5]))


def make_plan(bank):
    folder = bank.root / "dev"
    data = validated(bank)
    cost = Costs(bank, data[BASE]["model_bytes"])
    if any(cost(k) != v["model_bytes"] for k, v in data.items()):
        raise ValueError("Costs do not match deployed size")
    candidates = {tier: nominees(bank, data, cost, tier) for tier in TIER}
    diagnostic = [
        BASE,
        *PREVIOUS.values(),
        *(k for group in EXTRA.values() for k in group),
    ]
    cases = list(
        dict.fromkeys(
            [*diagnostic, *(k for group in candidates.values() for k in group)]
        )
    )
    if set(cases) - set(data):
        raise ValueError(("Missing measurements", set(cases) - set(data)))
    return {
        "tiers": candidates,
        "cases": cases,
        "counts": len(data),
        "payloads": len({d["payload_sha256"] for d in data.values()}),
        "inputs": {k: digest(folder / (k + ".json")) for k in data},
    }


def decision(bank, plan):
    data = validated(bank)
    check = validated(bank, "confirmation")
    if (
        set(check) != set(plan["cases"])
        or check[BASE]["data"]["split"] != "whole-v1:990-999"
    ):
        raise ValueError("Unexpected confirmation cases")
    for key, row in check.items():
        if any(
            row[f] != data[key][f]
            for f in ["payload_sha256", "model_bytes", "bank_hashes"]
        ):
            raise ValueError("The two AP scores must use identical artifacts")
    chosen = {}
    scores = {}
    for tier, candidates in plan["tiers"].items():
        points = {}
        for k in candidates:
            if not (data[k]["saturations"] or check[k]["saturations"]):
                points[k] = (data[k]["metrics"]["AP"] + check[k]["metrics"]["AP"]) * 0.5
        scores[tier] = points
        chosen[tier] = min(
            points, key=lambda k: (-points[k], data[k]["model_bytes"], k)
        )
    budgets = {k: int(data[BASE]["model_bytes"] * v[1]) for k, v in TIER.items()}
    return chosen, {
        "budgets": budgets,
        "scores": scores,
        "aggregation": "mean_AP",
        "ranking": "AP_desc_bytes_asc_key_asc",
        "development_at_nomination": plan["counts"],
        "nomination_digest": digest(bank.root / "finalists.json"),
        "confirmation": check[BASE]["data"],
    }


def comparisons(bank, chosen):
    uniform, other = controls(bank, chosen, PREVIOUS)
    for tier, key in chosen.items():
        uniform[tier] = matched(bank, key, "w")
        other[tier]["correlated"] = matched(bank, key, "c")
    for tier, (kind, group) in zip(TIER, EXTRA.items(), strict=True):
        for k in group:
            other[tier]["diagnostic_" + kind + "_" + k] = k
    return uniform, other


def confirm(session):
    bank = session.bank
    path = bank.root / "finalists.json"
    if not path.exists() and (bank.root / "confirmation").exists():
        raise ValueError("Confirmation results exist before nomination")
    plan = make_plan(bank)
    receipt(path, plan)
    for tier, group in plan["tiers"].items():
        print("Nominated", tier, len(group), group, flush=True)
    session.run(plan["cases"], "confirmation")


def lock(session):
    bank = session.bank
    plan = read(bank.root / "finalists.json")
    if make_plan(bank) != plan:
        raise ValueError("Development data changed after nomination")
    chosen, selection = decision(bank, plan)
    uniform, other = comparisons(bank, chosen)
    freeze(session, chosen, uniform, other, selection)


def verify(bank):
    spec = verify_ledgers(TAG)
    plan = read(bank.root / "finalists.json")
    if any(spec["ledgers"]["dev"][k] != v for k, v in plan["inputs"].items()):
        raise ValueError("Changed nomination data")
    data = validated(bank)
    prior = {k: data[k] for k in plan["inputs"]}
    cost = Costs(bank, prior[BASE]["model_bytes"])
    if plan["tiers"] != {tier: nominees(bank, prior, cost, tier) for tier in TIER}:
        raise ValueError("Could not reproduce nominees")
    chosen, info = decision(bank, plan)
    if info != spec["decision"] or chosen != {
        t: r["key"] for t, r in spec["chosen"].items()
    }:
        raise ValueError("Cannot reproduce the frozen decision")
    if comparisons(bank, chosen) != (spec["controls"], spec["comparisons"]):
        raise ValueError("Changed formal controls")
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("confirm", "lock", "verify"))
    arg = p.parse_args()
    s = Session(TAG)
    if arg.stage == "verify":
        print(verify(s.bank)["formal_keys"])
    else:
        {"confirm": confirm, "lock": lock}[arg.stage](s)
