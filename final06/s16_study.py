"""Single-region S16 screening followed by output-only BBAT weight calibration."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace

import torch

from adaptive.data import CrossDomain, inputs_manifest
from adaptive.dev import Features, utility
from adaptive.grids import decode
from adaptive.restore import Capture, bias_of, layers, solve
from adaptive.storage import Bank
from adaptive.strict_div import coordinates
from archive import setup_env
from infer import network
from score_integer import s16 as evaluate
from weight_grid import encode_adaptive

from . import b1
from .occupancy import OPTIONS, gather
from .protocol import BASE, RUN, check, original, read, sha, write
from .trim import trim

S = RUN / "s16"
ARCHIVED = {
    "w8": BASE,
    "balanced": "t7_t4_t7_p7",
    "compact": "p6_t4_t6_z1fp",
    "research": "t6_n6_l5_j6",
}
NECK = [
    "w4",
    "c4",
    "lsq4",
    "sd4",
    "lssd4",
    "n4",
    "t4",
    "l4",
    "p4",
    "g4",
    "h4",
    "j4",
    "b4",
    "f4",
]
CANDIDATES = ["p6_" + m + "_t6_p6" for m in NECK]


def bank_for(keys):
    bank = Bank("s16")
    for k in keys:
        for m in k.split("_"):
            if m not in OPTIONS.values():
                bank.info(m)
                bank.data(m)
    bank.root = S
    bank.store = S / "bank"
    bank.store.mkdir(exist_ok=True, parents=True)
    return bank


def reduced(bank, key, folder):
    raw = folder / "full"
    record = bank.export(key, raw)
    bank.verify_file(key, raw)
    stats = trim(raw, folder / "one")
    tag, net = network(folder / "one")
    if tag != "s16" or net.unused:
        raise ValueError("Unused parameter")
    # Pose AP uses the original 300 rows to avoid imposing the video threshold on AP.
    # Person metrics explicitly use the 06 video threshold and no site count cap.
    base = net.head

    def hybrid(self, features, task):
        if task == "detect":
            return b1.people(self, features, coordinates, development=True)
        return base(features, task)

    net.head = MethodType(hybrid, net)
    return net, record, stats


@torch.inference_mode()
def score(keys, mirror=False, *, bank=None):
    data = None
    view = "mirror" if mirror else "dev"
    keys = list(dict.fromkeys([BASE, *keys]))
    bank = bank if bank is not None else bank_for(keys)
    rows = {}
    reuse = Features(mirror)
    for key in keys:
        dest = bank.root / view / (key + ".json")
        if dest.exists():
            row = read(dest)
            if row["bank_hashes"] != {
                m: bank.info(m)["sha256"] for m in key.split("_")
            }:
                raise ValueError("Checkpoint mismatch")
            rows[key] = row
            continue
        if data is None:
            data = CrossDomain()
        with TemporaryDirectory(dir=S) as d:
            net, row, stats = reduced(bank, key, Path(d))
            reuse.attach(net, tuple(key.split("_")[:2]), False)
            score = data.score(reuse, Path(d))
            reuse.net = None
            row.update(score, data=data.data, view=view, one_class=stats)
            row["loss"] = (
                0 if key == BASE else utility(rows[BASE]["metrics"], row["metrics"])
            )
            source = original("s16") / view / (key + ".json")
            if source.exists():
                previous = read(source)
                if (
                    previous["payload_sha256"] != row["payload_sha256"]
                    or previous["data"] != data.data
                    or any(
                        abs(previous["metrics"][k] - v) > 1e-6
                        for k, v in row["metrics"].items()
                        if k != "person_AP"
                    )
                ):
                    raise ValueError(("Trimming changed BBAT predictions", key))
            write(dest, row)
            rows[key] = row
            print(view, key, row["loss"], row["metrics"], flush=True)
            del net
    if any(row["data"] != rows[BASE]["data"] for row in rows.values()):
        raise ValueError("Unpaired S16 experiment")
    return rows


def screen():
    rows = score([*CANDIDATES, *ARCHIVED.values()])
    order = sorted(
        CANDIDATES,
        key=lambda k: (rows[k]["loss"], rows[k]["one_class"]["model_bytes"], k),
    )
    data = {
        "zone": "neck",
        "fixed": ["p6", None, "t6", "p6"],
        "teacher": BASE,
        "start": order[0],
        "order": order,
        "loss": {k: rows[k]["loss"] for k in order},
        "data": rows[BASE]["data"],
        "modes": OPTIONS,
        "objective_sha256": sha(Path(__file__).with_name("occupancy.py")),
        "per_domain": 256,
        "seed": 1221,
        "trust": 0.7,
    }
    write(S / "screen.json", data)
    print(data, flush=True)


def child(key, mode):
    return key.rsplit("_", 1)[0] + "_" + OPTIONS[mode]


@torch.inference_mode()
def train(mode):
    plan = read(S / "screen.json")
    if plan["objective_sha256"] != sha(Path(__file__).with_name("occupancy.py")):
        raise ValueError("Different objective")
    start = plan["start"]
    bank = bank_for([start, BASE])
    items, receipt = inputs_manifest(plan["per_domain"], plan["seed"])
    m = OPTIONS[mode]
    key = child(start, mode)
    recipe = {
        "mode": mode,
        "student": start,
        "teacher": BASE,
        "images": receipt["image_digest"],
        "labels": receipt["label_digest"],
        "trust": plan["trust"],
        "loss": plan["objective_sha256"],
    }
    if not (bank.store / m).exists():
        with TemporaryDirectory(dir=S) as d:
            ref, _, _ = reduced(bank, BASE, Path(d) / "reference")
            net, _, _ = reduced(bank, start, Path(d) / "student")
            teacher = Capture(ref, False)
            student = Capture(net, True)
            try:
                moments, audit = gather(mode, teacher, student, items)
            finally:
                teacher.close()
                student.close()
        if audit != {d: plan["per_domain"] for d in ("bbat", "person", "mlb")}:
            raise ValueError("Missing domain")
        parts = bank.components(start)
        owned = {k: parts[k] for k, z in bank.owners.items() if z == "pose"}
        results = {}
        for zone, layer, _, _kind in layers():
            if zone != "pose":
                continue
            name = "graph.model." + layer
            k = bank.names[name + ".weight"]
            shape = bank.entries[k]["shape"]
            q, s, shift = decode(parts[k], torch.empty(shape, device="cuda"))
            w = (q * s).reshape(shape)
            bname = name + ".bias"
            bk, b = bias_of(bank, parts, bname)
            cov = moments.resolve(layer, shape[1])
            fitted, bias, record = solve(
                w,
                b,
                q,
                s,
                shift,
                cov,
                6,
                parts[k].get("alphabet"),
                plan["trust"],
                False,
            )
            owned[k] = fitted
            bias_fields, _ = encode_adaptive(bias, bname, "s16", permit_tail=False)
            owned[bk] = {u: v for u, v in bias_fields.items() if u != "tail"}
            results[layer] = record
        if len(results) != 9:
            raise ValueError("Unexpected calibration scope")
        bank.save(
            m, 6, owned, recipe, {"images": audit, "layers": results}, regions=["pose"]
        )
    if bank.info(m)["recipe"] != recipe:
        raise ValueError("Changed recipe")
    details = read(bank.store / m / "diagnostics.json")
    write(
        S / "training" / (mode + ".json"),
        {"key": key, "recipe": recipe, "sha256": bank.info(m)["sha256"], **details},
    )
    print(key, sum(v["changed"] for v in details["layers"].values()), flush=True)


def selected():
    start = read(S / "screen.json")["start"]
    return {"parent": start, **{m: child(start, m) for m in OPTIONS}}


def decide():
    candidates = selected()
    keys = [*candidates.values(), ARCHIVED["compact"]]
    dev = score(keys)
    flip = score(keys, True)
    # Pick before looking at formal labels. A previously deployed configuration can win.
    losses = {k: max(dev[k]["loss"], flip[k]["loss"]) for k in keys}
    order = sorted(
        keys,
        key=lambda k: (
            losses[k],
            dev[k]["loss"] + flip[k]["loss"],
            dev[k]["one_class"]["model_bytes"],
            k,
        ),
    )
    data = {
        "methods": candidates,
        "order": order,
        "chosen": order[0],
        "worst_view_loss": losses,
        "development": {k: dev[k]["metrics"] for k in dev},
        "flipped": {k: flip[k]["metrics"] for k in flip},
    }
    write(S / "decision.json", data)
    print(order, losses, flush=True)


@torch.inference_mode()
def formal():
    pick = read(S / "decision.json")
    keys = list(dict.fromkeys([BASE, ARCHIVED["compact"], *pick["methods"].values()]))
    bank = bank_for(keys)
    rows = {}
    for key in keys:
        dest = S / "formal" / (key + ".json")
        if not dest.exists():
            with TemporaryDirectory(dir=S) as d:
                folder = Path(d)
                net, _, stats = reduced(bank, key, folder)
                row = {"key": key, "single_class_sha256": stats["sha256"]}
                for name, split, n in [
                    ("bbat", "formal-val", 683),
                    ("mlb", "test", 408),
                ]:
                    res = evaluate(
                        net,
                        SimpleNamespace(
                            split=split,
                            batch=8,
                            limit=None,
                            out=folder,
                            integer_only=True,
                        ),
                    )
                    if res["images"] != n:
                        raise ValueError("Wrong detector partition")
                    row[name] = res
                write(dest, row)
                del net
        rows[key] = read(dest)
        print(
            key,
            rows[key]["bbat"]["ball_ap"]["AP50_95"],
            rows[key]["mlb"]["ball"]["f1"],
            flush=True,
        )
    write(S / "formal.json", {"chosen": pick["chosen"], "rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("screen", "decide", "formal", *OPTIONS))
    a = p.parse_args()
    write(RUN / "source.json", check())
    setup_env("s16")
    torch.manual_seed(1221)
    if a.action in OPTIONS:
        train(a.action)
    else:
        {"screen": screen, "decide": decide, "formal": formal}[a.action]()
