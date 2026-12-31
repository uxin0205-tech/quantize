"""Run the original 5,000-image batch-one detector, crops and Joint4 pose evaluator.

One finite queue. Each GPU stage uses the existing project lock, yield guard,
allocator limit and resumable evidence files. The CPU crop stage has no CUDA.
"""

import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from assess import REGISTRY, SYS, check_bundle, freeze
from config import DEPLOY, ENGINE, PROTOCOL, WORK, model_path, read, sha, tag, write
from final06 import system_eval as se
from run import run, worker
from study27 import stage
from study27.control import current

JOBS = WORK / "system-jobs"
POSE = "w6467"
M04 = DEPLOY / "06-m04"
STAGES = ("detect", "crop", "pose")
LEDGERS = {6: JOBS / "instructions.json"}


@contextmanager
def instruction_source(checker, bits, *, build=False):
    """An optional second, independent disassembly of the QAT detector kernels.

    A different cubin or disassembler falls back to fresh verification inside
    verified_sass.collect. Predictions and model outputs are never reused.
    """
    ledger = LEDGERS[bits]
    local = build or ledger.is_file()
    ctx = (
        patch.multiple(checker, HERE=SYS, SOURCE=(tag(bits),), INDEX=ledger)
        if local
        else nullcontext()
    )
    checker.load.cache_clear()
    try:
        with ctx:
            if build and not ledger.is_file():
                checker.build()
            if checker.INDEX.is_file():
                result = checker.load()
                if result is not None:
                    print(
                        current(),
                        "verified binary references",
                        len(result[1]),
                        flush=True,
                    )
            yield
    finally:
        checker.load.cache_clear()


def certify(bits):
    """Optional CPU-only preparation as soon as the first detection proof exists."""
    from final06 import verified_sass

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    name = tag(bits)
    validate(name, "detect", read(REGISTRY)["cases"][name])
    with instruction_source(verified_sass, bits, build=True):
        assert verified_sass.load() is not None
        print("Disassembly reference", sha(LEDGERS[bits]), flush=True)


def prepare():
    plan = freeze()
    assert se.BASE == "s16-m04"
    ref = se.HERE / "sources.json"
    assert se.lock() == read(ref)
    write(SYS / "sources.json", read(ref))
    assert sha(SYS / "sources.json") == sha(ref)
    design = read(PROTOCOL)
    assert sha(M04 / "models" / (POSE + ".qms")) == design["mamba"]
    assert sha(M04.parent / "rom/m04-int16.bin") == design["rom"]["m04"]
    for name, rec in plan.items():
        check_bundle(name, rec)
    return plan


def target(name, phase):
    return {
        "detect": SYS / "detections" / name,
        "crop": SYS / "crops" / name,
        "pose": SYS / "scores" / (name + "-" + POSE),
    }[phase] / "proof.json"


def person_dir(name):
    return WORK / "person" / name


def validate(name, phase, rec):
    det = read(target(name, "detect"))
    info = check_bundle(name, rec)
    assert det["profile"] == name and det["images"] == 5000
    assert det["threshold"] == 0.25 and det["batch"] == 1
    assert all(det[k] == info[k] for k in ("qms", "bytes", "manifest"))
    assert det["source"] == sha(SYS / "sources.json")
    assert not det["with_fp_opcode"] and det["kernels"] > 0
    assert len(det["shapes"]) == 28 and det["boxes_sha256"] == sha(
        target(name, "detect").with_name("boxes.json")
    )
    if phase == "detect":
        return det
    crops = read(target(name, "crop"))
    assert crops["source"] == det["source"] and crops["profile"] == name
    assert crops["boxes"] == det["boxes_sha256"] and crops["n"] == det["boxes"]
    person = read(person_dir(name) / (se.BASE + "-scores.json"))
    assert person["result"]["code"] == se.BASE == "s16-m04"
    assert person["result"]["box_threshold"] == 0.25
    assert person["source_sha"] == det["boxes_sha256"]
    assert person["matches_sha"] == sha(person_dir(name) / (se.BASE + "-matches.npz"))
    assert (
        person["result"]["images"] == 5000 and person["result"]["boxes"] == crops["n"]
    )
    if phase == "crop":
        return person["result"]
    assert phase == "pose"
    out = target(name, "pose").parent
    p = read(out / "proof.json")
    assert p["s16"] == name and p["m04"] == POSE
    assert p["inputs"] == sha(target(name, "crop")) and p["source"] == det["source"]
    assert p["manifest"] == sha(M04 / "SHA256SUMS")
    assert p["qms"] == read(PROTOCOL)["mamba"] and p["joint_group"] == 4
    assert p["batch"] == 1 and p["kernels"] > 0 and not p["with_fp_opcode"]
    assert p["machine"] == sha(out / "machine.json")
    assert p["outputs"] == sha(out / "outputs.npz")
    assert p["matches"] == sha(out / (se.BASE + "-matches.npz"))
    x = p["scores"]
    assert x["code"] == se.BASE == "s16-m04"
    assert (
        x["images"] == 5000 and x["boxes"] == crops["n"] and x["box_threshold"] == 0.25
    )
    return x


def task():
    name, phase = os.environ["QAT_NAME"], os.environ["QAT_PHASE"]
    rec = read(REGISTRY)["cases"][name]
    assert rec["backbone"] == 6 and name.startswith("c6")
    if phase == "detect":
        # The instruction checker reads previously verified cubin records from
        # the source study. Import it before redirecting *new* detection outputs.
        from final06 import system_detect, verified_sass

        assert verified_sass.HERE == se.HERE and verified_sass.HERE != SYS

    def model(label):
        assert label == name
        return model_path(label), check_bundle(label, rec)

    with (
        patch.object(se, "HERE", SYS),
        patch.multiple(stage, HERE=SYS, YOLO=WORK, model=model),
    ):
        if phase == "detect":
            with (
                patch.object(system_detect, "HERE", SYS),
                instruction_source(verified_sass, rec["backbone"]),
            ):
                system_detect.run(name, bundle=model(name)[0])
            stage.detection(name)
        elif phase == "crop":
            assert not os.environ["CUDA_VISIBLE_DEVICES"]
            result = stage.person(name)
            print(current(), name, "Person AP", result["AP"], flush=True)
            se.prepare(name)
        else:
            assert phase == "pose"
            from final06 import system_pose

            stage.detection(name)
            with patch.multiple(system_pose, HERE=SYS, runtime=lambda label: M04):
                system_pose.run(name, POSE)
    validate(name, phase, rec)


def main():
    plan = prepare()
    JOBS.mkdir(exist_ok=True)
    order = sorted(
        plan,
        key=lambda n: (
            ("PTQ", "reduced", "inherited").index(plan[n]["condition"]),
            plan[n]["seed"] or 0,
            -plan[n]["backbone"],
        ),
    )
    for i, name in enumerate(order, 1):
        for phase in STAGES:
            record = dict(
                last=current(), run=name, case=i, total=len(order), phase=phase
            )
            write(JOBS / "stage.json", record, mutable=True)
            dest = target(name, phase)
            if not dest.exists():
                env = dict(
                    os.environ,
                    QAT_NAME=name,
                    QAT_PHASE=phase,
                    OMP_NUM_THREADS="2",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MPLCONFIGDIR=str(WORK / "mpl"),
                    YOLO_CONFIG_DIR=str(JOBS / "ultralytics"),
                )
                if phase == "crop":
                    env["CUDA_VISIBLE_DEVICES"] = ""
                venv = "yolo" if phase == "detect" else "mambapose"
                py = ENGINE.parent / venv / ".venv/bin/python"
                print(current(), i, len(order), name, phase, flush=True)
                subprocess.run(
                    [str(py), "-B", "-u", str(Path(__file__).resolve()), "stage"],
                    cwd=ENGINE,
                    env=env,
                    check=True,
                )
            row = validate(name, phase, plan[name])
            print(
                current(),
                name,
                phase,
                "boxes",
                row["boxes"],
                "AP",
                row.get("AP"),
                flush=True,
            )
    write(
        JOBS / "complete.json",
        {
            "cases": sha(REGISTRY),
            "results": {name: [sha(target(name, p)) for p in STAGES] for name in order},
        },
    )
    write(
        JOBS / "stage.json",
        dict(last=current(), state="complete", total=len(order)),
        mutable=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["worker"]:
        worker(task)
    elif sys.argv[1:] in (["certify"], ["certify", "6"]):
        certify(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif sys.argv[1:] == ["stage"]:
        phase = os.environ["QAT_PHASE"]
        if phase == "crop":
            task()
        else:
            run(JOBS, [target(os.environ["QAT_NAME"], phase)], __file__)
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Run without arguments")
