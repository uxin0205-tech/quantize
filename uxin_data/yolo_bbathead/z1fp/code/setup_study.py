"""Paths and preregistered matched comparisons for the S16 BBAT head."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent
BBAT = DEST.parent
DATA = BBAT.parent
sys.path[:0] = [str(BBAT / "code"), str(DATA / "int16/code")]
from head_plan import (
    ENGINE,
    ORIGIN,
    ROOT,
    VIEWS,
    check_anchors,
    method_id,
    read,
    sha,
)
from head_plan import (
    key as key,
)

sys.path.insert(0, str(ENGINE))
OUT = ROOT / ".work/z1fp"
BINS = ENGINE / "deploy/06-int16/rom"
N, SEED = 256, 1221
# Start with the two 6-bit comparisons. No tuning on dev or final images.
PAIRS = {
    f"z{m.lower()}{b}fp": (m, b, method_id(m, b))
    for b in (6, 5, 7, 4)
    for m in ("H", "C")
}
PARENTS = [parent for _, _, parent in PAIRS.values()]
# Run every original head on direct-INT16 ROMs too, so even the baseline is matched.
CASES = [item for name, (_, _, base) in PAIRS.items() for item in (base, name)]


# Secondary, post-hoc decomposition at the user’s target width, kept outside the main ranking.
BRANCHES = {
    name[:-2] + kind: (name, kind)
    for name, (_, bits, _) in PAIRS.items()
    if bits == 6
    for kind in ("cls", "box")
}


def result(name, view):
    return OUT / "measurements" / f"{name}-{view}.json"


def jobs():
    for name in PAIRS:
        yield OUT / "bank" / name / "spec.json"
    for view in VIEWS:
        for name in CASES:
            yield result(name, view)


def inputs():
    from adaptive import restore
    from study27 import calibrate

    with calibrate.isolated("correct"):
        items, manifest = restore.inputs_manifest(N, SEED)
    assert (
        manifest["image_digest"]
        == read(ENGINE / "runs/s16/adaptive/bank/z1fp/spec.json")["recipe"]["images"]
    )
    return items, manifest


def audit_splits():
    import hashlib

    from final06.protocol import write
    from stepwise import splits
    from stepwise.calibration import register
    from study27 import baseball

    check_anchors()
    with baseball.locations():
        from shared import group

        assert register() == sha(ORIGIN / "design.json")
        items, record = inputs()
        known = read(ORIGIN / "splits.json")["sets"]
        by_domain = {}
        for domain, rows in items.items():
            paths = [r[0] for r in rows]
            by_domain[domain] = {splits.pixels(p) for p in paths}
            assert len(paths) == N
        images = set.union(*by_domain.values())
        groups = {group(p.name) for p, _, _ in items["bbat"]}
        audit = {}
        for (phase, domain), paths, n in splits.rows():
            if phase == "calibration" or (phase == "formal" and domain == "person"):
                continue
            name = phase + "_" + domain
            pix = [splits.pixels(p) for p in paths]
            assert (
                len(pix) == n
                and hashlib.sha256("".join(sorted(pix)).encode()).hexdigest()
                == known[name]["digest"]
            )
            audit[name] = {"images": n, "common_pixels": len(images.intersection(pix))}
            if domain == "bbat":
                audit[name]["common_groups"] = len(
                    groups.intersection({group(p.name) for p in paths})
                )
            print(name, audit[name], flush=True)
        assert all(
            r["common_pixels"] == r.get("common_groups", 0) == 0 for r in audit.values()
        )
        write(
            OUT / "splits.json",
            dict(
                views=audit,
                train={k: len(v) for k, v in by_domain.items()},
                distinct=len(images),
                image_digest=record["image_digest"],
                label_digest=record["label_digest"],
                seed=SEED,
                bb_groups=len(groups),
                design=sha(ORIGIN / "design.json"),
            ),
        )


if __name__ == "__main__":
    audit_splits()
