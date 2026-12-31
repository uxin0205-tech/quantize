"""Six-bit diagnostics. Retain the exact trained integers only in a single output branch."""

import sys

from setup_study import (
    BRANCHES,
    ORIGIN,
    OUT,
    PAIRS,
    VIEWS,
    check_anchors,
    key,
    read,
    result,
    sha,
)

# isort: split
from experiment_z import evaluate, head_bank
from run import run, worker


def variants(bank):
    for name, (full, branch) in BRANCHES.items():
        _, bits, parent = PAIRS[full]
        assert bits == 6
        # Independent post-training solves mean that the same fitted branch can be
        # inserted without estimating any additional parameters on development data.
        original = bank.components(key(parent))
        corrected = bank.data(full)
        diag = read(OUT / "deltas" / (full + ".json"))
        selected = {layer: d for layer, d in diag.items() if d["branch"] == branch}
        assert len(selected) == 3
        paths = {
            bank.names[layer + "." + suffix]
            for layer in selected
            for suffix in ("weight", "bias")
        }
        fields = {
            k: corrected[k] if k in paths else original[k]
            for k, v in bank.owners.items()
            if v == "pose"
        }
        assert len(paths) == 6 and paths <= set(fields) and len(fields) == 66
        recipe = dict(
            base=key(parent),
            from_fit=full,
            full_sha256=bank.info(full)["sha256"],
            branch=branch,
            calibration="inherited",
        )
        if not (bank.store / name).exists():
            bank.save(name, bits, fields, recipe, selected, ["pose"])
        assert bank.info(name)["recipe"] == recipe
        stored = bank.data(name)
        for k, group in fields.items():
            assert stored[k].keys() == group.keys() and all(
                stored[k][label].tobytes() == a.tobytes() for label, a in group.items()
            )
        print("Verified", name, len(paths), "tensors selected", flush=True)


def measure():
    import torch
    from stepwise.calibration import register
    from study27 import baseball

    with baseball.locations(), torch.inference_mode():
        check_anchors()
        assert register() == sha(ORIGIN / "design.json")
        bank = head_bank()
        variants(bank)
        evaluate(bank, BRANCHES)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["worker"]:
        worker(measure)
    elif sys.argv[1:] == ["prepare"]:
        variants(head_bank())
    elif not sys.argv[1:]:
        run(
            OUT / "branch-jobs",
            [result(k, v) for k in BRANCHES for v in VIEWS],
            __file__,
        )
    else:
        raise SystemExit("Choose prepare or run without arguments")
