"""Check exact pixel overlap for all nine subsets, also BBAT source-group overlap."""

import hashlib
import itertools
from collections import Counter
from pathlib import Path

import cv2
from adaptive import full
from final06.protocol import ROOT, read, write
from final06.system_eval import LABELS
from region_dev import person_subset
from study27 import baseball, calibrate

from .design import OUT, SEED


def pixels(f):
    x = cv2.imread(str(f))
    if x is None:
        raise FileNotFoundError(f)
    h = hashlib.sha256(str(x.shape).encode())
    h.update(x)
    return h.hexdigest()


def rows():
    from metrics import images_for

    with calibrate.isolated("correct"):
        train, _ = full.inputs_manifest(128, SEED)
    for name, items in train.items():
        yield ("calibration", name), [r[0] for r in items], 128
    coco = ROOT.parent / "yolo/coco2017/images/train2017"
    yield (
        ("development", "person"),
        [coco / i["file_name"] for i in person_subset()["images"]],
        384,
    )
    for phase, source, label, n in (
        ("development", "mlb", "dev", 256),
        ("development", "bbat", "search-val", 600),
        ("formal", "mlb", "test", 408),
        ("formal", "bbat", "formal-val", 683),
    ):
        yield (phase, source), [p for p, _, _ in images_for(label)], n
    yield (
        ("formal", "person"),
        [
            LABELS.parents[1] / "val2017" / i["file_name"]
            for i in read(LABELS)["images"]
        ],
        5000,
    )


def main():
    cv2.setNumThreads(1)
    with baseball.locations():
        from shared import group

        if baseball.identity() != read(baseball.DIR / "sources.json"):
            raise ValueError("Unexpected validation set")
        info = {}
        groups = {}
        examples = {}
        for (phase, source), paths, n in rows():
            if len(paths) != n:
                raise ValueError((phase, source, len(paths)))
            k = phase + "_" + source
            counter = Counter(pixels(p) for p in paths)
            examples[k] = set(counter)
            record = {
                "images": n,
                "unique": len(counter),
                "digest": hashlib.sha256(
                    "".join(sorted(counter.elements())).encode()
                ).hexdigest(),
            }
            if source == "bbat":
                groups[k] = {group(Path(p).name) for p in paths}
                record["groups"] = len(groups[k])
            info[k] = record
            print(k, n, record["unique"], flush=True)

    def pairs(sets):
        return [
            {"left": a, "right": b, "common": len(sets[a] & sets[b])}
            for a, b in itertools.combinations(sets, 2)
        ]

    report = {"sets": info, "pixels": pairs(examples), "bbat_groups": pairs(groups)}
    write(OUT / "splits.json", report)
    print(
        "Overlaps",
        [r for kind in ("pixels", "bbat_groups") for r in report[kind] if r["common"]],
    )


if __name__ == "__main__":
    main()
