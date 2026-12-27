"""Check calibration membership against development and formal image content."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

from archive import setup_env
from region_dev import person_subset
from region_layout import ROOT, read, write

from .data import digest, inputs_manifest, study


def main():
    setup_env("s16")
    from metrics import images_for
    from samples import group

    root = study("s16")
    coco = ROOT.parent / "yolo/coco2017"
    inputs = {}
    bbat = set()
    info = {}
    receipts = {p.name: p for p in root.glob("input_*.json")}
    receipts.update({p.name: p for p in (root / "input-v2").glob("input_*.json")})
    for p in receipts.values():
        recorded = read(p)
        images, _ = inputs_manifest(recorded["per_domain"], recorded["seed"])
        files = {p for items in images.values() for p, _, _ in items}
        inputs[p.stem] = files
        bbat.update(group(q.name) for q, _, _ in images["bbat"])
    fit = set.union(*inputs.values())
    paths = {"calibration": sorted(fit)}
    labels = {
        "bbat_dev": "search-val",
        "mlb_dev": "dev",
        "bbat": "formal-val",
        "mlb": "test",
        "mlb_val": "val",
        "mlb_A": "A",
        "mlb_B": "B",
    }
    for tag, part in labels.items():
        paths[tag] = [p for p, _, _ in images_for(part)]
    paths["person_dev"] = [
        coco / "images/train2017" / i["file_name"] for i in person_subset()["images"]
    ]
    paths["person"] = [
        coco / "images/val2017" / q.name
        for q in sorted((coco / "images/val2017").glob("*.jpg"))
    ]
    if len(paths["person"]) != 5000:
        raise ValueError("COCO membership")
    for tag in ("bbat_dev", "bbat"):
        current = {group(p.name) for p in paths[tag]}
        if current & bbat:
            raise ValueError("BBAT source leakage")
        bbat.update(current)
    hashes = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tag, files in paths.items():
            ids = list(pool.map(digest, files))
            common = {k: len(set(ids) & v) for k, v in hashes.items()}
            if any(common.values()):
                raise ValueError(("Repeated data", tag, common))
            hashes[tag] = set(ids)
            info[tag] = {
                "images": len(ids),
                "unique_bytes": len(set(ids)),
                "ordered_hash": hashlib.sha256("".join(ids).encode()).hexdigest(),
                "overlap": common,
            }
            print(tag, len(ids), len(set(ids)), flush=True)
    doc = {
        "bbat_cross_split_group_overlap": 0,
        "calibration": {k: len(v) for k, v in inputs.items()},
        "partitions": info,
    }
    path = root / "overlap.json"
    if not path.exists():
        write(path, doc)
    elif read(path) != doc:
        raise ValueError("Membership changed")


if __name__ == "__main__":
    main()
