"""Evaluate actual packed four-region networks on identical cached development inputs."""

import argparse
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from archive import setup_env
from infer import network
from region_dev import Baseball, Pose
from region_layout import (
    METHODS,
    REGIONS,
    ROOT,
    Factory,
    home,
    key_of,
    policy_of,
    read,
    write,
)


def singles(tag):
    base = dict.fromkeys(REGIONS[tag], "w8")
    yield base
    for method in METHODS:
        for zone in REGIONS[tag]:
            yield {**base, zone: method}


def uniform(tag):
    for method in METHODS:
        yield dict.fromkeys(REGIONS[tag], method)


def baseline_check(tag, result):
    if tag == "s16":
        ref = read(ROOT / "runs/s16/dev_rgb/scores.json")["results"]
        expected = {
            "ball_AP": 100 * ref["ball_ap"]["AP50_95"],
            "bat_AP": 100 * ref["bat_ap"]["AP50_95"],
            "ball_F1": 100 * ref["ball"]["f1"],
            "bat_F1": 100 * ref["bat"]["f1"],
            "endpoints": 100 * ref["points"]["point10"] / ref["points"]["visible"],
        }
        if not 0 < result["metrics"]["person_AP"] <= 100:
            raise ValueError("Unexpected person result")
    else:
        ref = read(ROOT / "runs/m04/dev_integer/scores.json")["results"]
        expected = {"AP": ref["scores"]["AP"]}
        if result["scans"] != ref["scan_saturations_updates"]:
            raise ValueError("State counters differ")
    for name, v in expected.items():
        if abs(result["metrics"][name] - v) > 1e-7:
            raise ValueError(("Baseline mismatch", expected, result))


@torch.inference_mode()
def run(tag, policies, cache=None):
    root = home(tag)
    score_dir = root / "dev"
    score_dir.mkdir(parents=True, exist_ok=True)
    cases = list(
        dict.fromkeys(
            [
                key_of(tag, dict.fromkeys(REGIONS[tag], "w8")),
                *[key_of(tag, p) for p in policies],
            ]
        )
    )
    if all((score_dir / (key + ".json")).is_file() for key in cases):
        return
    if cache is None:
        cache = {}
    if tag not in cache:
        setup_env(tag)
        torch.manual_seed(1219)
        cache[tag] = (Factory(tag), Baseball() if tag == "s16" else Pose())
        print("Development partition", cache[tag][1].data, flush=True)
    factory, data = cache[tag]
    for i, key in enumerate(cases):
        out = score_dir / (key + ".json")
        policy = policy_of(tag, key)
        if out.is_file():
            old = read(out)
            if (
                old["data"] != data.data
                or old["policy"] != policy
                or old["base_sha256"] != factory.meta["base_sha256"]
                or old["bank_hashes"]
                != {m: factory.meta["sha256"][m] for m in set(policy.values()) - {"w8"}}
            ):
                raise ValueError(f"Run identity mismatch {key}")
            if i == 0:
                baseline_check(tag, old)
            continue
        start = time.monotonic()
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "packed"
            report = factory.materialize(policy, folder)
            name, net = network(folder)
            if name != tag or net.unused:
                raise ValueError("Unbound parameters")
            result = data.score(net, Path(tmp))
            if i == 0:
                baseline_check(tag, result)
            if tag == "m04" and sum(c[1] for c in result["scans"]) != 1238740992:
                raise ValueError("Missing SS2D updates")
            report.update(
                result,
                model=tag,
                data=data.data,
                base_sha256=factory.meta["base_sha256"],
                bank_hashes={
                    method: factory.meta["sha256"][method]
                    for method in sorted(set(policy.values()) - {"w8"})
                },
                seconds=time.monotonic() - start,
            )
            write(Path(tmp) / "result.json", report)
            os.link(Path(tmp) / "result.json", out)
            print(
                f"{i + 1}/{len(cases)}",
                key,
                report["model_bytes"],
                {k: round(v, 4) for k, v in result["metrics"].items()},
                result.get("saturations", ""),
                round(report["seconds"], 1),
                flush=True,
            )
            del net


def explore(tag):
    import region_search as search

    root = home(tag)
    cache = {}
    if (root / "selection.json").exists():
        raise FileExistsError("Selection already frozen")
    for stage in ("extra", "joint", "neighbors"):
        plan = root / ("plan_" + stage + ".json")
        if plan.exists():
            cases = read(plan)
        else:
            data = search.load(tag)
            if stage == "extra":
                cases = [key_of(tag, p) for p in search.extras(tag)]
            elif stage == "joint":
                cases = search.propose(tag, data)
            else:
                cases = search.neighbors(tag, data, 12)
            write(plan, cases)
        print(stage, len(cases), cases, flush=True)
        run(tag, [policy_of(tag, name) for name in cases], cache=cache)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    p.add_argument("--singles", action="store_true")
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--explore", action="store_true")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--cases", nargs="*", default=[])
    p.add_argument("--export")
    args = p.parse_args()
    tag = args.tag
    if args.explore:
        explore(tag)
        return
    if args.export:
        policy = policy_of(tag, args.export)
        report = Factory(tag).materialize(policy, home(tag) / "packed" / args.export)
        record = read(home(tag) / "dev" / (args.export + ".json"))
        if any(v != record[k] for k, v in report.items()):
            raise ValueError("Changed packed model")
        print(report)
        return
    cases = []
    if args.controls:
        record = read(home(tag) / "selection.json")
        cases.extend(policy_of(tag, k) for k in record["controls"].values())
    if args.singles:
        cases.extend(singles(tag))
    if args.uniform:
        cases.extend(uniform(tag))
    cases.extend(policy_of(tag, k) for k in args.cases)
    run(tag, cases)


if __name__ == "__main__":
    main()
