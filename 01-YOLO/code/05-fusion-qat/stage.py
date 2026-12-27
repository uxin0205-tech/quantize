"""Use the frozen group-06 system, without making another COCO scoring implementation."""

import argparse
from tempfile import TemporaryDirectory

from final06.protocol import read, sha
from final06.system_eval import BASE, HERE, LABELS, boxes_for, scoring

from .plan import ARMS, SEEDS, YOLO, name


def model(tag):
    folder = YOLO / "models" / tag
    proof = read(folder / "model.json")
    fit = read(YOLO / "fits" / (tag + ".json"))
    initial = read(HERE / "detections/ynlsq4/proof.json")
    from final06.protocol import RUN

    ref = read(RUN / "followup/models/ynlsq4/model.json")
    if (
        ref["qms"] != initial["qms"]
        or ref["raw"]["payload_sha256"] != read(YOLO / "cache/index.json")["parent"]
    ):
        raise ValueError("Wrong baseline")
    if (
        proof["key"] != fit["key"]
        or proof["raw"]["bank_hashes"][tag] != fit["bank"]
        or proof["raw"]["policy"]
        != {"backbone": "p6", "neck": tag, "detect": "t6", "pose": "z1fp"}
    ):
        raise ValueError("Mismatched fit and deployment")
    for key in ("p6", "t6", "z1fp"):
        if proof["raw"]["bank_hashes"][key] != ref["raw"]["bank_hashes"][key]:
            raise ValueError("A frozen group was modified")
    if proof["qms"] != sha(folder / "runtime/models" / (tag + ".qms")):
        raise ValueError("Model bytes changed")
    return folder, proof


def detection(tag):
    path = HERE / "detections" / tag
    p = read(path / "proof.json")
    if tag not in ("ynlsq4", "compact", "ynw4", "ynf4", "w8", "balanced"):
        _, record = model(tag)
        for k in ("qms", "bytes", "manifest"):
            if record[k] != p[k]:
                raise ValueError("Incorrect detector artifact")
    if (
        len(p["shapes"]) != 28
        or p["batch"] != 1
        or p["threshold"] != 0.25
        or p["with_fp_opcode"]
        or p["images"] != 5000
    ):
        raise ValueError(("S16 protocol mismatch", tag))
    for key, digest in p["shapes"].items():
        if sha(path / "shapes" / (key + ".json")) != digest:
            raise ValueError(key)
    return boxes_for(tag), p


def person(tag):
    inputs, det = detection(tag)
    out = YOLO / "person" / tag
    out.parent.mkdir(exist_ok=True, parents=True)
    _, score, _ = scoring()
    if not out.exists():
        with TemporaryDirectory(dir=out.parent) as tmp:
            from pathlib import Path

            score.OUT = Path(tmp) / "person"
            score.OUT.mkdir()
            score.evaluate(inputs, BASE, False, 0.25, len(inputs), det["boxes_sha256"])
            score.OUT.rename(out)
    info = read(out / (BASE + "-scores.json"))
    if (
        info["source_sha"] != det["boxes_sha256"]
        or info["result"]["images"] != 5000
        or info["result"]["boxes"] != len(inputs)
        or info["annotations_sha"] != sha(LABELS.with_name("instances_val2017.json"))
        or info["matches_sha"] != sha(out / (BASE + "-matches.npz"))
    ):
        raise ValueError("Person AP receipt changed")
    return info["result"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["detect", "crop", "pose", "person"])
    tags = [name(a, s) for a in ARMS for s in SEEDS]
    p.add_argument(
        "tag", choices=tags + ["ynlsq4", "compact", "ynw4", "ynf4", "w8", "balanced"]
    )
    cfg = p.parse_args()
    tag = cfg.tag
    if cfg.task == "person":
        return person(tag)
    if tag not in tags:
        raise ValueError("Refusing to change reference data")
    folder, _ = model(tag)
    if cfg.task == "detect":
        from final06.system_detect import run

        run(tag, bundle=folder)
        detection(tag)
    elif cfg.task == "crop":
        from final06.system_eval import prepare

        person(tag)
        prepare(tag)
    else:
        from final06.system_pose import run

        detection(tag)
        run(tag, "w6467")
        proof = read(HERE / "scores" / (tag + "-w6467") / "proof.json")
        ref = read(HERE / "scores/ynlsq4-w6467/proof.json")
        if any(
            proof[k] != ref[k]
            for k in (
                "source",
                "m04",
                "qms",
                "bytes",
                "manifest",
                "batch",
                "joint_group",
                "with_fp_opcode",
            )
        ):
            raise ValueError("Pose model changed")


if __name__ == "__main__":
    main()
