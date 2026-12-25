"""Test whether the signs of input correlations matter at fixed weight precision, dev only."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from archive import setup_env
from infer import network
from region_dev import Baseball, Pose
from region_layout import CORRELATED, REGIONS, Factory, home, read, region, write
from region_round import project, training_inputs


@torch.no_grad()
def main(tag):
    root = home(tag)
    output = root / "signs.json"
    if output.exists():
        raise FileExistsError(output)
    setup_env(tag)
    selected = read(root / "selection.json")["chosen"]
    store = Factory(tag)
    _, named, observer, means, cal = training_inputs(tag, store)
    entries = {e["name"]: e for e in store.header["entries"]}
    needed = defaultdict(set)
    for row in selected.values():
        store.arrays(row["policy"])
        for z, m in row["policy"].items():
            if m in CORRELATED:
                needed[z].add(m)
    methods = sorted(set().union(*needed.values()))
    for m in methods:
        store.arrays(dict.fromkeys(REGIONS[tag], "w" + m[-1]))
    data = Baseball() if tag == "s16" else Pose()
    if any(row["data"] != data.data for row in selected.values()):
        raise ValueError("Development data changed")
    report = {"model": tag, "data": data.data, "calibration": cal, "trials": []}
    for seed in (None, 1219, 1220, 1221):
        rng = np.random.default_rng(seed) if seed is not None else None
        # Start from the identical uniform grid for every trial. Only the
        # matrix used in coordinate descent changes; deploy no new metadata.
        for m in methods:
            store.values[m] = dict(store.values["w" + m[-1]])
        changes = defaultdict(int)
        for name, entry in entries.items():
            z = region(tag, entry)
            if z not in needed:
                continue
            h, g = observer.get(name, name in means)
            if rng is not None:
                s = rng.integers(0, 2, size=h.shape[:2], dtype=np.int8) * 2 - 1
                signs = torch.from_numpy(s).to(h.device)
                altered = h * signs[:, :, None] * signs[:, None, :]
                if not torch.equal(h.abs(), altered.abs()) or not torch.equal(
                    h.diagonal(dim1=1, dim2=2), altered.diagonal(dim1=1, dim2=2)
                ):
                    raise ValueError("Invalid sign randomization")
                h = altered
            for m in sorted(needed[z]):
                info = project(
                    tag,
                    name,
                    named,
                    means,
                    entries,
                    store.values["w" + m[-1]],
                    store.values[m],
                    h,
                    g,
                    int(m[-1]),
                )
                changes[(z, m)] += info["changed"]
        for tier, reference in selected.items():
            with TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp) / "weights"
                policy = reference["policy"]
                model = store.materialize(policy, folder)
                if model["model_bytes"] != reference["model_bytes"]:
                    raise ValueError("Changed cost")
                replay = model["payload_sha256"] == reference["payload_sha256"]
                if seed is None and replay:
                    result = {
                        k: v
                        for k, v in reference.items()
                        if k in ("metrics", "saturations")
                    }
                elif seed is not None and replay:
                    raise ValueError("Expected different code assignments")
                else:
                    label, net = network(folder)
                    if label != tag or net.unused:
                        raise ValueError("Unexpected model")
                    result = data.score(net, Path(tmp))
                    if (
                        tag == "m04"
                        and sum(c[1] for c in result["scans"]) != 1238740992
                    ):
                        raise ValueError("Missing scan updates")
                    del net
                row = {
                    "seed": seed,
                    "tier": tier,
                    "identical_to_locked": replay,
                    **model,
                    "changed_from_uniform": sum(
                        changes[z, m] for z, m in policy.items()
                    ),
                    "metrics": result["metrics"],
                }
                if tag == "m04":
                    row["saturations"] = result["saturations"]
                report["trials"].append(row)
                print(
                    seed,
                    tier,
                    replay,
                    row["changed_from_uniform"],
                    {k: round(v, 4) for k, v in row["metrics"].items()},
                    flush=True,
                )
    write(output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    main(p.parse_args().tag)
