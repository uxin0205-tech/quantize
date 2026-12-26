"""Validate development ledgers and persist immutable candidate and control manifests."""

import math
from datetime import datetime, timezone

from region_layout import read, write

from .data import digest, study
from .dev import BASE, ledger, utility
from .storage import policy


def validated(bank, folder="dev"):
    tag = bank.tag
    data = ledger(tag, folder)
    first = data[BASE]
    seen = {}
    for key, row in data.items():
        methods = policy(tag, key)
        if (
            row["model"] != tag
            or row["key"] != key
            or row["policy"] != methods
            or row["data"] != first["data"]
        ):
            raise ValueError(("Inconsistent development run", key))
        if set(row["metrics"]) != set(first["metrics"]) or not all(
            math.isfinite(x) for x in row["metrics"].values()
        ):
            raise ValueError(("Metrics", key))
        if row["bank_hashes"] != {m: bank.info(m)["sha256"] for m in methods.values()}:
            raise ValueError(("Changed candidate", key))
        if abs(row["loss"] - utility(first["metrics"], row["metrics"])) > 1e-8:
            raise ValueError(("Incorrect utility", key))
        if seen.setdefault(row["payload_sha256"], row["metrics"]) != row["metrics"]:
            raise ValueError(("Non-deterministic identical payload", key))
    return data


def widths(bank, key):
    return tuple(bank.info(m)["bits"] for m in key.split("_"))


def controls(bank, chosen, old):
    uniform = {}
    other = {}
    for tier, key in chosen.items():
        depth = widths(bank, key)
        uniform[tier] = "_".join("w" + str(b) for b in depth)
        peer = "_".join("w8" if b == 8 else "c" + str(b) for b in depth)
        other[tier] = {"correlated": peer, "previous": old[tier]}
        parents = []
        for method in key.split("_"):
            ref = bank.info(method).get("recipe", {}).get("student")
            if ref and ref not in parents:
                parents.append(ref)
        for i, ref in enumerate(parents):
            other[tier]["parent" + str(i)] = ref
    return uniform, other


def freeze(session, chosen, uniform, other, selection):
    bank = session.bank
    tag = bank.tag
    root = study(tag)
    formal = list(
        dict.fromkeys(
            [
                BASE,
                *chosen.values(),
                *uniform.values(),
                *(m for group in other.values() for m in group.values()),
            ]
        )
    )
    session.run(formal)
    data = validated(bank)
    for tier, key in chosen.items():
        for ctrl in (uniform[tier], other[tier]["correlated"]):
            if widths(bank, key) != widths(bank, ctrl):
                raise ValueError("Control bit widths")
        if data[key]["model_bytes"] > selection["budgets"][tier]:
            raise ValueError("Exceeded byte budget")
        if tag == "m04" and data[key]["saturations"]:
            raise ValueError("Saturation in development")
    archived = {k: data[k] for k in formal}
    methods = {
        m: bank.info(m) for m in sorted({m for key in formal for m in key.split("_")})
    }
    report = {
        "tag": tag,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "formal_keys": formal,
        "chosen": {tier: data[key] for tier, key in chosen.items()},
        "controls": uniform,
        "comparisons": other,
        "records": archived,
        "methods": methods,
        "decision": selection,
        "development": len(data),
        "unique_payloads": len({v["payload_sha256"] for v in data.values()}),
        "ledgers": {
            folder: {p.stem: digest(p) for p in sorted((root / folder).glob("*.json"))}
            for folder in ("dev", "mirror" if tag == "s16" else "confirmation")
        },
    }
    write(root / "locked.json", report)
    print("Locked", tag, chosen, formal, flush=True)


def verify_ledgers(tag):
    root = study(tag)
    lock = read(root / "locked.json")
    for folder, files in lock["ledgers"].items():
        if files != {p.stem: digest(p) for p in sorted((root / folder).glob("*.json"))}:
            raise ValueError("Development ledger changed after lock")
    return lock


def s16_pairs(lock):
    """Add explicitly exploratory contrasts without modifying the locked selections."""
    keys = {tier: r["key"] for tier, r in lock["chosen"].items()}
    compare = {
        tier: {
            "w8": BASE,
            "control": lock["controls"][tier],
            **lock["comparisons"][tier],
        }
        for tier in keys
    }
    fixed = compare["balanced"]["same_as_previous_bits"]
    keys["reference"] = fixed
    compare["reference"] = {"w8": BASE, "previous": compare["balanced"]["previous"]}
    if "parent0" in compare["compact"]:
        keys["compact_parent"] = compare["compact"]["parent0"]
        compare["compact_parent"] = {
            method: key
            for method, key in compare["compact"].items()
            if method.endswith("_neck")
        }
    return {tier: (key, compare[tier]) for tier, key in keys.items()}
