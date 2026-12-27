"""Finite supplementary S16 calibration audit, isolated from all historical banks."""

import argparse
import fcntl
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from final06.protocol import PUB, ROOT, RUN, original, read, sha, write
from final06.system_eval import HERE

from . import baseball, stage
from .batch import process
from .control import OUT
from .plan import source

CAL = OUT / "calibration"
OLD = original("s16")
CONFIG = {
    "r27b": ("balanced", "ct7_ct4_ct7_p7"),
    "r27c": ("compact", "p6_ct4_ct6_c27fp"),
}
FIT = ("f4", "j4", "n4", "n6", "n7")
FULL = ("h4", "t4", "t6", "t7")
KEEP = ("p6", "p7")
VERSIONS = ("replay", "correct")
MODULES = (
    "control",
    "plan",
    "batch",
    "baseball",
    "stage",
    "external",
    "labels",
    "calibrate",
    "local_error",
)
SEED = 1220


def schedule():
    def job(env, action, arg, path):
        return (env, "external", ["calibration", action, arg], path)

    events = [job("yolo", "ptq", v, CAL / v / "results.json") for v in VERSIONS]
    events.append(job("yolo", "diagnostic", "both", CAL / "local.json"))
    events.append(job("yolo", "reference", "balanced", CAL / "baseball/balanced.json"))
    for tag in CONFIG:
        events.extend(
            [
                job("yolo", "pack", tag, CAL / "models" / tag / "model.json"),
                job("yolo", "detect", tag, HERE / "detections" / tag / "proof.json"),
                job("cpu", "crop", tag, HERE / "crops" / tag / "proof.json"),
                job(
                    "mambapose",
                    "pose",
                    tag,
                    HERE / "scores" / (tag + "-w6467") / "proof.json",
                ),
                job("yolo", "ball", tag, CAL / "baseball" / (tag + ".json")),
            ]
        )
    return events


def registration():
    paths = [
        ROOT / "adaptive" / (name + ".py")
        for name in (
            "data",
            "fit",
            "full",
            "survey",
            "grids",
            "feedback",
            "storage",
            "restore",
        )
    ]
    paths += [
        ROOT / "study27" / "CALIBRATION.md",
        OLD / "locked.json",
        CAL / "labels.json",
        RUN / "s16/reduction.json",
        HERE / "sources.json",
        OUT / "itinerary.json",
        baseball.DIR / "sources.json",
    ]
    for ref, _ in CONFIG.values():
        paths.append(HERE / "scores" / (ref + "-w6467") / "proof.json")
    for m in KEEP + FIT + FULL + ("z1fp",):
        p = OLD / "bank" / m
        if sha(p / "ints.npz") != read(p / "spec.json")["sha256"]:
            raise ValueError("Archive mismatch " + m)
        paths.append(p / "spec.json")
    labels = read(CAL / "labels.json")
    if sha(ROOT / "adaptive/data.py") != labels["reader"]:
        raise ValueError("Check the geometry again")
    sets = {}
    for r in labels["sets"]:
        manifest = read(OLD / "input-v2" / f"input_{r['images']}_{r['seed']}.json")
        if (r["v2"], r["images_sha256"], r["labels_sha256"]) != (
            manifest["label_digest"],
            manifest["image_digest"],
            manifest["person_files"],
        ):
            raise ValueError("Wrong calibration membership")
        sets[r["seed"]] = {
            sha(ROOT.parent / "yolo/coco2017/images/train2017" / p)
            for p in manifest["sources"]["person"]
        }
    if len(sets[1222]) != 128 or sets[1222] & (sets[1220] | sets[1221]):
        raise ValueError("Overlapping diagnostic images")
    return {
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "fixed_pose": "w6467",
        "seed": SEED,
        "recalibrate": FIT + FULL,
        "global_frozen": KEEP,
        "compare": CONFIG,
        "count": len(schedule()),
        "diagnostic_images": 128,
        "jobs": [
            [env, mod, args, str(f.relative_to(ROOT))]
            for env, mod, args, f in schedule()
        ],
        "bootstrap_seed": 1213,
        "draws": 10000,
        "two_sided_alpha": 0.0125,
    }


def check_originals():
    from adaptive.storage import Bank

    bank = Bank("s16")
    old = read(RUN / "s16/reduction.json")["models"]
    for ref, _ in CONFIG.values():
        with TemporaryDirectory(dir=CAL) as tmp:
            report = bank.export(old[ref]["key"], Path(tmp) / "raw")
            if report["payload_sha256"] != old[ref]["source_sha256"]:
                raise ValueError("Archive changed")
    if any(bank.info(k)["recipe"]["localized"] != 0 for k in KEEP):
        raise ValueError("Expected global-only base groups")


@contextmanager
def isolated(version):
    from adaptive import data, fit, full, restore, storage, survey

    from .labels import historical

    if version not in VERSIONS:
        raise ValueError(version)
    root = CAL / version
    root.mkdir(exist_ok=True)

    def local(tag):
        if tag != "s16":
            raise ValueError(tag)
        return root

    def inputs(n, seed):
        samples, record = data.inputs_manifest(n, seed)
        ref = next(v for v in read(CAL / "labels.json")["sets"] if v["seed"] == seed)
        if (record["image_digest"], record["label_digest"]) != (
            ref["images_sha256"],
            ref["v2"],
        ):
            raise ValueError("Unexpected people")
        if version == "replay":
            # Only the matched reconstruction of the archived model uses these coordinates.
            samples = {
                **samples,
                "person": [
                    (p, None, historical(p)[0]) for p, _, _ in samples["person"]
                ],
            }
            record = data.audit_sources(samples, n, seed)
            if (
                record != read(OLD / f"input_{n}_{seed}.json")
                or record["label_digest"] != ref["v1"]
            ):
                raise ValueError("Wrong archived labels")
        return samples, record

    with ExitStack() as stack:
        for module in (survey, fit, full, storage, restore):
            stack.enter_context(patch.object(module, "study", local))
        for module in (survey, full, restore):
            stack.enter_context(patch.object(module, "inputs_manifest", inputs))
        yield root


def remap(bank, m, alias):
    # New keys keep development files separate even when the nominal recipe is unchanged.
    values = bank.data(m)
    if (bank.store / alias).is_dir():
        if bank.info(alias)["sha256"] != bank.info(m)["sha256"]:
            raise ValueError("Modified alias")
        return
    spec = bank.info(m)
    aliased = bank.save(
        alias,
        spec["bits"],
        values,
        {**spec["recipe"], "source": m, "person_reader": "v2"},
        read(bank.store / m / "diagnostics.json"),
        spec["regions"],
    )
    if aliased["sha256"] != spec["sha256"]:
        raise ValueError("Alias must store identical integer fields")


def local_bank(version="correct"):
    from adaptive.storage import Bank

    bank = Bank("s16")
    for m in KEEP:
        bank.data(m)
    bank.root = CAL / version
    bank.store = bank.root / "bank"
    return bank


def ptq(version):
    import torch

    from adaptive import fit, full, survey

    with baseball.locations(), isolated(version) as work:
        moments = work / "moments_1220"
        if not (moments / "summary.json").exists():
            survey.main(SEED)
        fit.main(FIT, SEED)
        full.main(FULL, SEED)
        status = {}
        for m in FIT + FULL:
            old = read(OLD / "bank" / m / "spec.json")
            obj = read(work / "bank" / m / "spec.json")
            if any(
                obj[k] != old[k] for k in ("bits", "regions", "base_sha256", "codebook")
            ):
                raise ValueError("Configuration changed")
            status[m] = {
                "sha256": obj["sha256"],
                "identical_to_archive": obj["sha256"] == old["sha256"],
            }
        torch.cuda.empty_cache()
    bank = local_bank(version)
    if version == "correct":
        for m in FULL:
            remap(bank, m, "c" + m)
    result = {
        "version": version,
        "data": sha(CAL / "labels.json"),
        "moments": sha(moments / "summary.json"),
        "bank": status,
    }
    write(work / "results.json", result)
    print(result, flush=True)


def refit_ball(bank):
    import torch

    from adaptive import restore
    from infer import network
    from region_layout import source as packed

    key = "p6_ct4_ct6_p6"
    with baseball.locations(), isolated("correct"), torch.inference_mode():
        items, record = restore.inputs_manifest(256, 1221)
        _, net = network(packed("s16"))
        teacher = restore.Capture(net, False)
        try:
            restore.fit(bank, items, record, teacher, key, "c27", "f")
        finally:
            teacher.close()
        previous = read(OLD / "bank/z1fp/spec.json")
        current = bank.info("c27fp")
        if current["bits"] != previous["bits"] or current["recipe"] != {
            **previous["recipe"],
            "student": key,
        }:
            raise ValueError("Head restoration differs")


def model(tag):
    _, key = CONFIG[tag]
    folder = CAL / "models" / tag
    info = read(folder / "model.json")
    if (
        info["profile"] != tag
        or info["key"] != key
        or info["model"] != "s16"
        or info["qms"] != sha(folder / "runtime/models" / (tag + ".qms"))
        or info["manifest"] != sha(folder / "runtime/SHA256SUMS")
    ):
        raise ValueError("Supplementary model mismatch")
    for m in set(key.split("_")):
        bank = (OLD if m in KEEP else CAL / "correct") / "bank" / m
        if info["raw"]["bank_hashes"][m] != read(bank / "spec.json")["sha256"]:
            raise ValueError("Changed model fields")
    return folder, info


@contextmanager
def reference_ball():
    """Expose the official single-class bundle under the experimental loader."""
    from final06 import extension_ball

    with TemporaryDirectory(dir=CAL) as tmp:
        root = Path(tmp)
        d = root / "models/balanced"
        d.mkdir(parents=True)
        (d / "runtime").symlink_to(PUB / "06-s16", target_is_directory=True)
        meta = read(RUN / "s16/reduction.json")["models"]["balanced"]
        write(
            d / "model.json", {"key": meta["key"], "reduction": meta, "anchored": False}
        )
        with patch.multiple(extension_ball, NAMES=("balanced",), LAB=root, OUT=CAL):
            yield extension_ball


def execute(action, arg):
    lock = read(CAL / "plan.json")
    if not any([action, arg] == r[2][1:] for r in lock["jobs"]):
        raise ValueError("Unplanned calibration job")
    for f, digest in lock["inputs"].items():
        if sha(ROOT / f) != digest:
            raise ValueError("Changed calibration input: " + f)
    if action == "ptq":
        return ptq(arg)
    if action == "reference":
        with baseball.locations(), reference_ball() as ext:
            if baseball.identity() != read(baseball.DIR / "sources.json"):
                raise ValueError("Unexpected baseline sports set")
            return ext.evaluate(arg)
    if action == "diagnostic":
        from .local_error import run

        return run()
    tag = arg
    ref, key = CONFIG[tag]
    if action == "pack":
        from archive import setup_env
        from final06.method_package import export_model

        setup_env("s16")
        bank = local_bank()
        if ref == "compact":
            refit_ball(bank)
        export_model(tag, "s16", key, bank, CAL / "models" / tag)
        model(tag)
        return
    folder, info = model(tag)
    with patch.object(stage, "model", model):
        if action == "detect":
            from final06.system_detect import run

            run(tag, bundle=folder)
            stage.detection(tag)
        elif action == "crop":
            from final06.system_eval import prepare

            print(tag, stage.person(tag)["AP"], flush=True)
            prepare(tag)
        elif action == "pose":
            from final06.system_pose import run

            stage.detection(tag)
            run(tag, "w6467")
            prior = read(HERE / "scores" / (ref + "-w6467") / "proof.json")
            rec = read(HERE / "scores" / (tag + "-w6467") / "proof.json")
            if any(
                rec[k] != prior[k]
                for k in (
                    "qms",
                    "manifest",
                    "source",
                    "batch",
                    "joint_group",
                    "with_fp_opcode",
                )
            ):
                raise ValueError("Different pose model")
        elif action == "ball":
            from final06 import extension_ball

            with (
                baseball.locations(),
                patch.multiple(extension_ball, NAMES=tuple(CONFIG), LAB=CAL, OUT=CAL),
            ):
                if baseball.identity() != read(baseball.DIR / "sources.json"):
                    raise ValueError("Different baseball test")
                extension_ball.evaluate(tag)
            if read(CAL / "baseball" / (tag + ".json"))["qms"] != info["qms"]:
                raise ValueError("Wrong baseball artifact")
        else:
            raise ValueError(action)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    cfg = p.parse_args()
    if cfg.register:
        check_originals()
        write(CAL / "plan.json", registration())
        print(len(schedule()), sha(CAL / "plan.json"))
        return
    with (OUT / "gpu.lock").open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(OUT / "protocol.json", source())
        if (
            not (CAL / "plan.json").is_file()
            or read(OUT / "score-queue.json").get("end") is None
        ):
            raise ValueError(
                "Register after checking data, finish YOLO measurements before recalibration"
            )
        write(CAL / "plan.json", registration())
        process("calibration", schedule(), MODULES)


if __name__ == "__main__":
    main()
