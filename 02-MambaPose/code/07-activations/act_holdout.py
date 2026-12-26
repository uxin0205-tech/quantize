"""Independent image-level holdouts drawn from unused fit images after nomination."""

import hashlib

from torch.utils.data import DataLoader, Subset

from region_dev import Pose, checksum
from region_layout import ROOT as PROJECT
from region_layout import read

from .data import study
from .m04_data import TAG, prepare, raw_rgb, receipt


def prior_images():
    upstream = PROJECT.parent / "system/mamba_part/results"
    used = set(read(upstream / "fit-ids.json")["image_ids"])
    for file in sorted(study(TAG).glob("fit_*.json")):
        used.update(read(file)["image_ids"])
    return used


def order(img, name="activation-v1"):
    return hashlib.sha256(f"{name}:{img}".encode()).digest()


# Earlier cohorts are always excluded before ordering the remaining images.
COHORTS = (
    ("activation-v1", "activation", 900),
    ("mirror-v1", "mirror", 1200),
    ("two-bit-v1", "two_bit", 1500),
    ("scale6-v1", "scale6", 1800),
    ("narrow-v1", "narrow", 1600),
    ("twin-v1", "twin", 1700),
    ("combined-v1", "combined", 2000),
    ("routing-v1", "routing", 1800),
    ("levels-v1", "levels", 1900),
    ("switch-v1", "switch", 2000),
)


def cohort(name):
    if name not in {k for k, _, _ in COHORTS}:
        raise ValueError("Unknown holdout")
    used = set()
    for label, folder, n in COHORTS:
        root = study(TAG) / folder
        if label == name:
            return root, n, used
        recorded = read(root / "images.json")
        ids = set(recorded["image_ids"])
        if recorded["split"] != label or len(ids) != n or ids & used:
            raise ValueError(("Changed or overlapping earlier holdout", label))
        used.update(ids)
    raise ValueError(name)


class Holdout(Pose):
    def __init__(self, name="activation-v1"):
        root, count, excluded = cohort(name)
        if not (root / "finalists.json").is_file():
            raise ValueError("Nominate before evaluating holdout")
        prepare()
        from pose import DATA
        from research.data import partition_id, train_loader
        from xtcocotools.coco import COCO

        loader = train_loader("fit", seed=1220, workers=0, batch_size=64)
        dataset = loader.dataset
        self.metainfo = dataset.metainfo
        aug = {"RandomFlip", "RandomHalfBody", "RandomBBoxTransform"}
        transforms = dataset.pipeline.transforms
        if {
            type(t).__name__
            for t in transforms
            if type(t).__name__.startswith("Random")
        } != aug:
            raise ValueError("Unknown augmentations")
        dataset.pipeline.transforms = [
            t for t in transforms if type(t).__name__ not in aug
        ]
        used = prior_images() | excluded
        data = []
        for k in range(len(dataset)):
            r = dataset.get_data_info(k)
            im = int(r["img_id"])
            if im not in used:
                data.append((k, im, int(r["id"])))
        choices = sorted({img for _, img, _ in data}, key=lambda img: order(img, name))
        pick = set(choices[:count])
        dev_path = PROJECT.parent / "system/mamba_part/results/development-ids.json"
        others = set(read(dev_path)["image_ids"]) | set(
            read(study(TAG) / "confirmation.json")["image_ids"]
        )
        others.update(
            x["id"]
            for x in read(DATA / "annotations/person_keypoints_val2017.json")["images"]
        )
        if (
            len(pick) != count
            or len(used) != 26181 + len(excluded)
            or (used | others) & pick
            or any(partition_id(i) >= 980 for i in pick)
        ):
            raise ValueError("Overlapping holdout")
        take = [idx for idx, img, _ in data if img in pick]
        expected = [person for idx, img, person in data if img in pick]
        self.batches = []
        ids, images = [], []
        stream = DataLoader(
            Subset(dataset, take),
            batch_size=64,
            shuffle=False,
            num_workers=3,
            collate_fn=loader.collate_fn,
            drop_last=False,
        )
        h = hashlib.sha256()
        for batch in stream:
            pixels = raw_rgb(batch)
            h.update(pixels.numpy().tobytes())
            samples = [s.cpu().to_dict() for s in batch["data_samples"]]
            ids.extend(int(s["id"]) for s in samples)
            images.extend(int(s["img_id"]) for s in samples)
            self.batches.append((pixels.cuda(), samples))
        if ids != expected or len(ids) != len(set(ids)) or set(images) != pick:
            raise ValueError("Incomplete holdout rows")
        doc = read(DATA / "annotations/person_keypoints_train2017.json")
        self.gt = COCO()
        self.gt.dataset = {
            "images": [r for r in doc["images"] if r["id"] in pick],
            "annotations": [r for r in doc["annotations"] if r["image_id"] in pick],
            "categories": doc["categories"],
        }
        self.gt.createIndex()
        if set(self.gt.imgs) != pick or set(ids) - set(self.gt.anns):
            raise ValueError("COCO ground truth mismatch")
        self.data = {
            "images": len(pick),
            "crops": len(ids),
            "crop_ids": checksum(ids),
            "split": name,
            "excluded_fit": len(used),
            "eligible_images": len(choices),
            "overlap": 0,
            "input_sha256": h.hexdigest(),
        }
        receipt(root / "images.json", {**self.data, "ids": ids, "image_ids": images})
        print("Independent evaluation", self.data, flush=True)
