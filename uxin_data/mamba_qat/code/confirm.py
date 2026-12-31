"""Diagnostic AP on the fixed 586-image annotated-box split, separate from YOLO."""

import os
import sys

import design as d
from design import WORK, read


def validate_membership():
    from final06 import system_eval as se

    source = read(d.plan.ORIGIN / "confirmation.json")
    images = set(source["image_ids"])
    assert len(images) == 586 and source["crops"] == len(source["ids"]) == 1654
    assert not images.intersection(x["id"] for x in read(se.LABELS)["images"])
    assert not images.intersection(read(d.CAL)["image_ids"])
    for seed in d.SEEDS:
        info = read(d.CACHE / f"fit_{seed}_2048_plain.json")
        assert not images.intersection(info["image_ids"])
    return {k: v for k, v in source.items() if k not in ("ids", "image_ids")}


def check(names):
    from adaptive.m04_data import prepare
    from final06.m04_study import score

    expected = validate_membership()
    prepare()
    b = d.bank()
    b.root = WORK
    checks = score(b, [d.key(n) for n in names], "confirmation")
    for n in names:
        row = checks[d.key(n)]
        assert row["data"] == expected and row["joint_group"] == 4
        assert not row["saturations"]
        assert all(row[k] == v for k, v in d.model_record(n).items())


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        os.environ["M04_CONFIRM"] = ",".join(sys.argv[1:]) or "ptq,all"
        del sys.argv[1:]
    names = tuple(
        n for group in os.environ["M04_CONFIRM"].split(",") for n in d.cases(group)
    )
    outputs = [WORK / "confirmation" / (d.key(n) + ".json") for n in names]
    d.queue(__file__, WORK / "fixed-boxes", outputs, lambda: check(names))
