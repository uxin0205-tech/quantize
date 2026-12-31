"""Independent formal passes for frozen choices. Every distinct bundle is scored on COCO and both sports sets."""

import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from final06.protocol import read, sha, write
from final06.system_eval import BASE, HERE

from .design import BITS, OUT, physical

POSE = "w6467"
EVIDENCE = OUT / "formal"
PLAN = OUT / "formal-plan.json"
EMPTY_POSE = {"AP": 0.0, "F1": 0.0, "boxes": 0, "images": 5000}


def design():
    plan = read(PLAN)
    if plan["locked"] != sha(OUT / "locked.json"):
        raise ValueError("Selections changed")
    return plan


def method(tag):
    return design()["models"][tag]


def codec(key):
    if any(m in ("trif", "t2") or BITS[m] == 2 for m in key.split("_")):
        from .codec import allow_plain

        return allow_plain()
    return nullcontext()


def model(tag):
    folder = OUT / "models" / tag
    info = read(folder / "model.json")
    key = method(tag)
    bank = read(OUT / "calibration.json")["models"]
    extra = read(OUT / "matched/complete.json")
    if sha(OUT / "matched/complete.json") != design()["matched"] or extra[
        "index"
    ] != sha(OUT / "matched/index.json"):
        raise ValueError("Supplementary calibration changed")
    bank.update(read(OUT / "matched/index.json")["models"])
    base = read(OUT / "dev/w8_w8_w8_w8.json")
    expected = {
        m: base["bank_hashes"][m] if m == "w8" else bank[m[1:]]["digest"]
        for m in physical(key).split("_")
    }
    qms = folder / "runtime/models" / (tag + ".qms")
    if (
        info["profile"] != tag
        or info["model"] != "s16"
        or info["key"] != physical(key)
        or info["raw"]["bank_hashes"] != expected
        or info["qms"] != sha(qms)
        or info["bytes"] != qms.stat().st_size
        or info["manifest"] != sha(folder / "runtime/SHA256SUMS")
        or info["reduction"]["removed_parameters"] != 60909
        or info["reduction"]["source_sha256"] != info["raw"]["payload_sha256"]
    ):
        raise ValueError(("Wrong detector", tag))
    f = OUT / "dev" / (key + ".json")
    if not f.is_file():
        f = OUT / "matched/dev" / f.name
    if not f.is_file():
        f = OUT / "budget/repeat/dev" / f.name
    cost = read(OUT / "budget/complete.json")["chosen"].get(key)
    if cost:
        pkg = cost["package"]
        if (
            pkg["qms"] != info["qms"]
            or pkg["bytes"] != info["bytes"]
            or pkg["payload"] != info["reduction"]["sha256"]
        ):
            raise ValueError("Different weights in the budget experiment")
    if f.is_file():
        event = read(f)
        if (
            event["one_class"] != info["reduction"]
            or event["payload_sha256"] != info["raw"]["payload_sha256"]
        ):
            raise ValueError(("Changed weights after selection", key))
    return folder, info


def activation(tag):
    mode = design()["activation"].get(tag)
    if mode is None:
        return nullcontext()
    from .boundary import packaged

    return packaged(mode)


def pack(tag):
    from archive import setup_env
    from final06.method_package import export_model

    from .calibration import LocalBank

    setup_env("s16")
    dest = OUT / "models" / tag
    key = method(tag)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp, codec(key), activation(tag):
            output = Path(tmp) / tag
            export_model(tag, "s16", physical(key), LocalBank(), output)
            output.rename(dest)
    model(tag)


def ball(tag, info):
    from final06 import extension_ball
    from study27 import baseball

    from .sensitivity import formal

    with (
        baseball.locations(),
        codec(method(tag)),
        activation(tag),
        patch.multiple(extension_ball, NAMES=(tag,), LAB=OUT, OUT=OUT),
    ):
        if baseball.identity() != read(baseball.DIR / "sources.json"):
            raise ValueError("Sports test changed")
        with formal(tag):
            extension_ball.evaluate(tag)
    result = read(OUT / "baseball" / (tag + ".json"))
    if (
        result["qms"] != info["qms"]
        or result["key"] != info["key"]
        or result["single_class_sha256"] != info["reduction"]["sha256"]
    ):
        raise ValueError("Wrong sports model")


def det_path(tag):
    return HERE / "detections" / tag / "proof.json"


def score_path(tag):
    return HERE / "scores" / (tag + "-" + POSE) / "proof.json"


def pose_identity(tag, boxes):
    """Accept reuse only on identical *ordered* official box files, including all scores."""
    f = score_path(tag)
    p = read(f)
    d = read(det_path(tag))
    crop = HERE / "crops" / tag / "proof.json"
    anchor = read(score_path("w8"))
    if (
        d["boxes_sha256"] != boxes
        or sha(det_path(tag).with_name("boxes.json")) != boxes
        or read(crop)["boxes"] != boxes
        or p["inputs"] != sha(crop)
        or p["s16"] != tag
        or p["m04"] != POSE
        or p["with_fp_opcode"] != 0
        or p["batch"] != 1
        or p["joint_group"] != 4
        or p["source"] != sha(HERE / "sources.json")
        or p["outputs"] != sha(f.with_name("outputs.npz"))
        or p["machine"] != sha(f.with_name("machine.json"))
        or p["matches"] != sha(f.with_name(BASE + "-matches.npz"))
        or any(p[k] != anchor[k] for k in ("manifest", "qms", "bytes", "source"))
        or p["scores"]["images"] != 5000
        or p["scores"]["box_threshold"] != 0.25
        or p["scores"]["boxes"] != d["boxes"]
    ):
        raise ValueError(("Wrong downstream pose evaluation", tag))
    return p


def downstream(tag):
    d = read(det_path(tag))
    if not d["boxes"]:
        return None
    plan = design()
    for parent in [*plan["anchors"], *plan["models"]]:
        if parent == tag:
            break
        if (
            score_path(parent).is_file()
            and read(det_path(parent))["boxes_sha256"] == d["boxes_sha256"]
        ):
            pose_identity(parent, d["boxes_sha256"])
            return parent
    return tag


def route(tag):
    return EVIDENCE / (tag + "-route.json")


def crop(tag):
    from final06.system_eval import prepare
    from study27.stage import person

    parent = downstream(tag)
    d = read(det_path(tag))
    if parent is not None:
        print(tag, "person AP", person(tag)["AP"], flush=True)
        if parent == tag and not (HERE / "crops" / tag / "proof.json").is_file():
            prepare(tag)
    write(
        route(tag),
        {"pose_source": parent, "boxes": d["boxes_sha256"], "plan": sha(PLAN)},
    )
    print(tag, "pose source", parent, flush=True)


def link(tag):
    entry = read(route(tag))
    if (
        entry["boxes"] != read(det_path(tag))["boxes_sha256"]
        or entry["plan"] != sha(PLAN)
        or entry["pose_source"] != downstream(tag)
    ):
        raise ValueError("Unverified crop routing")
    return entry["pose_source"]


def finish(tag, info, detection):
    parent = link(tag)
    if parent is not None:
        from study27.stage import person

        person_ap = person(tag)["AP"]
        p = pose_identity(parent, detection["boxes_sha256"])
        scores = p["scores"]
    else:
        # There are ground truths but no detections above the frozen threshold.
        # No MambaPose invocation can occur. Record this explicitly, with no fake predictions.
        if detection["boxes"] != 0:
            raise ValueError(tag)
        person_ap = 0.0
        scores = dict(EMPTY_POSE)
    f = OUT / "baseball" / (tag + ".json")
    result = read(f)
    if (
        result["single_class_sha256"] != info["reduction"]["sha256"]
        or result["qms"] != info["qms"]
        or result["bbat"]["images"] != 683
        or result["mlb"]["images"] != 408
    ):
        raise ValueError("Test not finished")
    row = {
        "tag": tag,
        "key": method(tag),
        "qms": info["qms"],
        "bytes": info["bytes"],
        "pose_source": parent,
        "scores": scores,
        "person_ap": person_ap,
        "model": sha(OUT / "models" / tag / "model.json"),
        "detections": sha(det_path(tag)),
        "poses": sha(score_path(parent)) if parent else None,
        "sports": sha(f),
        "plan": sha(PLAN),
    }
    write(EVIDENCE / (tag + ".json"), row)
    print(
        tag,
        "person / pose AP",
        person_ap,
        scores["AP"],
        "pose source",
        parent,
        flush=True,
    )


def execute(action, tag):
    if action == "equivalence":
        from .replay import equivalence

        print(equivalence(run=True))
        return
    if action == "pack":
        return pack(tag)
    folder, info = model(tag)
    if action == "ball":
        return ball(tag, info)
    from study27 import stage

    with patch.object(stage, "model", model), patch.object(stage, "YOLO", OUT):
        if action in ("detect", "eager"):
            if action == "detect":
                from .replay import detect

                detect(tag, folder)
            else:
                from final06.system_detect import run

                run(tag, bundle=folder)
            stage.detection(tag)
            return
        _, evidence = stage.detection(tag)
        if action == "crop":
            return crop(tag)
        if action == "pose":
            from final06.system_pose import run

            if link(tag) != tag:
                raise ValueError("Unexpected pose request")
            run(tag, POSE)
            pose_identity(tag, evidence["boxes_sha256"])
        elif action == "finish":
            finish(tag, info, evidence)
        else:
            raise ValueError(action)


if __name__ == "__main__":
    execute(*sys.argv[1:])
