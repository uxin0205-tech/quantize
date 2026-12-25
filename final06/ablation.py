"""Run the frozen four-region factorial configurations on the final 06 pipeline."""

import argparse
import csv
import os
from tempfile import TemporaryDirectory

from .protocol import ROOT, RUN, read, sha, write
from .system_eval import HERE, lock

STUDY = RUN / "thesis/ablation"
DESIGN = RUN / "thesis/design.csv"
Y = {"y" + m + "4": f"p6_{m}4_t6_z1fp" for m in "jhnl"}
M = {"m" + m + "4": f"{m}4_{m}4_{m}4_w8" for m in "jhnb"}
CTRL = {"compact": "p6_t4_t6_z1fp", "balanced": "t7_t4_t7_p7"}
INTEGRATED = ("parent", "vector", "mstart", "mvector")
SCORES = (
    [(y, "w6467") for y in Y]
    + [("compact", m) for m in M]
    + [("balanced", m) for m in INTEGRATED]
)


def model(name):
    if name not in Y and name not in M:
        raise ValueError(name)
    return STUDY / "models" / name


def validate():
    if lock() != read(HERE / "sources.json"):
        raise ValueError("Changed system source")
    with DESIGN.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    expected = {(a, "f6_f4_f6_c7") for a in (*Y.values(), CTRL["compact"])} | {
        (CTRL["compact"], b) for b in (*M.values(), "t4_t4_t4_w8")
    }
    if len(rows) != 10 or {(r["s16"], r["m04"]) for r in rows} != expected:
        raise ValueError("Changed plan")
    for row in rows:
        if sha(ROOT / row["weight_source"]) != row["sha256"]:
            raise ValueError(row["method"])
    STUDY.mkdir(exist_ok=True, parents=True)


def package(name):
    from adaptive.storage import Bank

    from .method_package import export_model

    tag, k = ("s16", Y[name]) if name in Y else ("m04", M[name])
    bank = Bank(tag)
    export_model(name, tag, k, bank, model(name))
    verify_package(name)


def verify_package(name, *, full=True):
    path = model(name)
    meta = read(path / "model.json")
    root = path / "runtime"
    if full:
        from .runtime import verify_tree

        verify_tree(root)
    if (
        meta["key"] != {**Y, **M}[name]
        or meta["profile"] != name
        or meta["anchored"]
        or meta["manifest"] != sha(root / "SHA256SUMS")
        or meta["qms"] != sha(root / "models" / (name + ".qms"))
    ):
        raise ValueError(("Changed model", name))
    if name in M:
        dev = read(ROOT / "runs/m04/adaptive/dev" / (M[name] + ".json"))
        if dev["payload_sha256"] != meta["raw"]["payload_sha256"]:
            raise ValueError("M04 development weights differ")
    return meta


def baseball(name):
    import torch

    from adaptive.storage import Bank
    from archive import setup_env

    from .method_package import baseball_metrics

    setup_env("s16")
    torch.manual_seed(1221)
    key = {**Y, **CTRL}[name]
    expected = (
        read(RUN / "s16/reduction.json")["models"][name]
        if name in CTRL
        else verify_package(name)["reduction"]
    )
    with TemporaryDirectory(dir=STUDY) as t:
        from pathlib import Path

        r = baseball_metrics(Bank("s16"), key, Path(t))
    if r["single_class_sha256"] != expected["sha256"]:
        raise ValueError("Mismatch with deployed detector")
    write(STUDY / "baseball" / (name + ".json"), r)
    print(
        name,
        r["bbat"]["ball_ap"]["AP50_95"],
        r["bbat"]["bat_ap"]["AP50_95"],
        r["mlb"]["ball"]["f1"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["pack", "baseball", "detect", "crops", "score", "person"]
    )
    p.add_argument("name")
    p.add_argument("pose", nargs="?")
    args = p.parse_args()
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    validate()
    name = args.name
    if args.action == "pack":
        package(name)
    elif args.action == "baseball":
        baseball(name)
    elif args.action == "score":
        from .system_pose import run

        m = args.pose
        if (name, m) not in SCORES:
            raise ValueError((name, m))
        folder = None
        if m in M:
            verify_package(m)
            folder = model(m)
        if m in ("mstart", "mvector"):
            folder = RUN / "followup/models" / m
        run(name, m, bundle=folder)
    elif name not in Y:
        raise ValueError(name)
    elif args.action == "detect":
        from .system_detect import run

        verify_package(name)
        run(name, bundle=model(name))
    elif args.action == "crops":
        from .system_eval import prepare

        prepare(name)
    elif args.action == "person":
        from .ablation_analysis import person

        person(name)
    if args.action in ("score", "person", "baseball"):
        # The combined table is a derivative. Preserve independently verified scores.
        from .thesis_combined import combine

        try:
            combine()
        except (OSError, KeyError, ValueError, TypeError) as error:
            print("Combined table update failed", repr(error), flush=True)


if __name__ == "__main__":
    main()
