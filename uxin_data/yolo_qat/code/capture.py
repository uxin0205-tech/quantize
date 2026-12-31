"""Prepare a separate integer feature cache for each backbone, with the original split."""

import hashlib
import sys
from unittest.mock import patch

from config import (
    BACKBONES,
    ENGINE,
    ORIGIN,
    PRIOR,
    SPLITS,
    STUDY,
    WORK,
    cache,
    key,
    locked,
    model,
    read,
    sha,
    weights,
    write,
)
from run import run, worker

AUDIT = WORK / "images.json"


def digest(names):
    return hashlib.sha256("\n".join(map(str, names)).encode()).hexdigest()


def prepare():
    import cv2
    from setup_study import inputs
    from stepwise import splits
    from stepwise.calibration import register
    from study27 import baseball

    cv2.setNumThreads(1)
    protocol = locked()
    with baseball.locations():
        assert register() == sha(ORIGIN / "design.json")
        items, receipt = inputs()
        images = [r[0] for r in items["person"]]
        old = read(STUDY / "neck/cache/index.json")
        assert (
            old["source"]
            == receipt["image_digest"]
            == read(PRIOR / "splits.json")["image_digest"]
        )
        names = [p.name for p in images]
        assert len(set(names)) == len(images) == 256
        for group, chunk in (("train", names[:192]), ("check", names[192:])):
            saved = [n for row in old["samples"][group] for n in row["images"]]
            assert sorted(chunk) == sorted(saved) and len(saved) == SPLITS[group]
        fingerprints = [splits.pixels(p) for p in images]
        assert len(set(fingerprints)) == 256
        checks = {}
        for (phase, dom), paths, n in splits.rows():
            if phase == "calibration" and dom != "person":
                continue
            group = phase + "_" + dom
            vals = [splits.pixels(p) for p in paths]
            assert len(vals) == n
            assert (
                digest_list(vals)
                == read(ORIGIN / "splits.json")["sets"][group]["digest"]
            )
            in_fit = len(set(vals) & set(fingerprints[:192]))
            in_check = len(set(vals) & set(fingerprints[192:]))
            if phase != "calibration":
                assert in_fit == in_check == 0
            checks[group] = dict(n=n, common_fit=in_fit, common_holdout=in_check)
            print(group, checks[group], flush=True)
        write(
            AUDIT,
            dict(
                design=protocol,
                source=old["source"],
                checks=checks,
                fit=digest(fingerprints[:192]),
                holdout=digest(fingerprints[192:]),
                names=digest(names),
                distinct=len(set(fingerprints)),
            ),
        )
        print("Split verified", sha(AUDIT), flush=True)


def digest_list(values):
    return hashlib.sha256("".join(sorted(values)).encode()).hexdigest()


def capture():
    import torch
    from setup_study import inputs
    from study27 import baseball, neck
    from study27.control import current

    assert read(AUDIT)["design"] == locked()
    torch.manual_seed(1227)
    with baseball.locations():
        items, receipt = inputs()
        assert receipt["image_digest"] == read(AUDIT)["source"]
        assert digest(r[0].name for r in items["person"]) == read(AUDIT)["names"]
        src = read(STUDY / "neck/cache/index.json")
        for b in BACKBONES:
            directory = cache(b)
            directory.mkdir(exist_ok=True)
            done = directory / "complete.json"
            if done.exists():
                assert read(done)["index"] == sha(directory / "index.json")
                continue
            print(
                current(),
                "Capturing",
                key(b),
                "against",
                key(b, teacher=True),
                flush=True,
            )
            with patch.multiple(
                neck,
                CACHE=directory,
                PARENT=key(b),
                TEACHER=key(b, teacher=True),
                bank_at=weights,
                model=model,
                training_records=lambda: (items, receipt),
            ):
                neck.capture()
            info = read(directory / "index.json")
            assert info["source"] == src["source"]
            for split in SPLITS:
                ours = info["samples"][split]
                assert len(ours) == len(src["samples"][split])
                for entry, old in zip(ours, src["samples"][split], strict=True):
                    assert (
                        entry["images"] == old["images"]
                        and entry["count"] == old["count"]
                    )
                    assert sha(directory / entry["file"]) == entry["sha256"]
            assert len(info["samples"]["train"]) == 101
            if b == 6:
                assert (
                    info["parent"]
                    == read(PRIOR / "measurements/vh6-dev.json")["payload_sha256"]
                )
            write(
                done,
                dict(
                    index=sha(directory / "index.json"),
                    images=sha(AUDIT),
                    bits=b,
                    parent=info["parent"],
                    teacher=info["teacher"],
                    capture=sha(ENGINE / "study27/neck.py"),
                ),
            )
            torch.cuda.empty_cache()
        assert read(cache(6) / "complete.json")["bits"] == 6


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["audit"]:
        prepare()
    elif sys.argv[1:] == ["worker"]:
        worker(capture)
    elif not sys.argv[1:]:
        assert read(AUDIT)["design"] == locked()
        run(
            WORK / "capture-jobs",
            [cache(b) / "complete.json" for b in BACKBONES],
            __file__,
        )
    else:
        raise SystemExit("Use audit or run without arguments")
