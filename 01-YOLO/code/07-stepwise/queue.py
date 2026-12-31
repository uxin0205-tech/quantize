"""Finite, restartable evaluation of the frozen experiment. One foreground worker."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor

from final06.protocol import read, sha, write
from study27.control import OUT as PREVIOUS
from study27.control import current

from .design import OUT
from .plan import register
from .runner import run
from .validate import EVIDENCE, PLAN, det_path, link, model, route, score_path


def run_one(tag, eager):
    def task(env, step, proof):
        if proof.is_file():
            return
        run(env, "validate", step, tag)
        if not proof.is_file():
            raise ValueError(("Missing job output", proof))

    task("yolo", "pack", OUT / "models" / tag / "model.json")
    _, meta = model(tag)
    task("yolo", "eager" if eager else "detect", det_path(tag))
    if meta["qms"] != read(det_path(tag))["qms"]:
        raise ValueError("Detection model mismatch")
    task("cpu", "crop", route(tag))
    task("yolo", "ball", OUT / "sensitivity/formal" / (tag + ".json"))
    parent = link(tag)
    if parent == tag:
        task("mambapose", "pose", score_path(tag))
    dest = EVIDENCE / (tag + ".json")
    task("cpu", "finish", dest)
    row = read(dest)
    if (
        row["plan"] != sha(PLAN)
        or row["detections"] != sha(det_path(tag))
        or row["sports"] != sha(OUT / "baseball" / (tag + ".json"))
        or row["model"] != sha(OUT / "models" / tag / "model.json")
        or row["pose_source"] != parent
        or (parent and row["poses"] != sha(score_path(parent)))
    ):
        raise ValueError(("Mismatched final evidence", tag))
    print(tag, method_label(row), "AP", row["scores"]["AP"], flush=True)
    return sha(dest)


def method_label(row):
    return row["key"] + (
        " via " + row["pose_source"] if row["pose_source"] else " no boxes"
    )


def sequence(eager, until):
    if not (OUT / "locked.json").is_file():
        raise ValueError("Finish selection before downstream validation")
    if not (OUT / "budget/axes.json").is_file():
        run("yolo", "budget", "axes")
    # One CPU-only compression process can run while the independent GPU
    # controls are being measured. All work stays inside this foreground job.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pricing = None
        if not (OUT / "budget/grid.json").is_file():
            pricing = pool.submit(run, "packing", "budget", "prices")
        if not (OUT / "matched/complete.json").is_file():
            run("yolo", "matched")
        if not eager and not (OUT / "equivalence/verified.json").is_file():
            run("yolo", "validate", "equivalence", "w8")
        if not (OUT / "sensitivity/complete.json").is_file():
            run("yolo", "sensitivity")
        if pricing:
            pricing.result()
    if not (OUT / "budget/complete.json").is_file():
        run("yolo", "budget", "confirm")
    plan = register()
    if until is not None and until not in plan["models"]:
        raise ValueError(("Unknown end point", until))
    queue = {
        "plan": sha(PLAN),
        "start": current(),
        "models": list(plan["models"]),
        "eager": eager,
        "completed": {},
    }
    path = OUT / "progress.json"
    print("Locked", queue, flush=True)
    for tag in plan["models"]:
        if (
            tag in plan["activation"]
            and not (OUT / "activation/complete.json").is_file()
        ):
            run("yolo", "boundary")
        queue.update(current=tag, updated=current())
        write(path, queue, mutable=True)
        queue["completed"][tag] = run_one(tag, eager)
        if until == tag:
            break
    queue.update(
        current=None,
        updated=current(),
        complete=len(queue["completed"]) == len(plan["models"]),
    )
    write(path, queue, mutable=True)
    if queue["complete"]:
        write(OUT / "formal.json", {"plan": sha(PLAN), "completed": queue["completed"]})
    print(queue["updated"], "Verified models", len(queue["completed"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--eager", action="store_true", help="Use the original eager detector"
    )
    p.add_argument("--until", help="Run only through this model, inclusive")
    cfg = p.parse_args()
    PREVIOUS.mkdir(parents=True, exist_ok=True)
    with (PREVIOUS / "gpu.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sequence(cfg.eager, cfg.until)


if __name__ == "__main__":
    main()
