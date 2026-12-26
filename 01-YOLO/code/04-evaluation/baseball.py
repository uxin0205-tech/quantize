"""First stage. Reproduce the control, then finish the missing S16 comparisons."""

from dataclasses import replace

from final06.extension_queue import plan, report
from final06.protocol import read, write
from final06.queue import execute, stamp

from .shared import CAP, OUT, RESERVE

BATCH = OUT / "01-yolo"


def jobs():
    for job in plan():
        if job.cmd.startswith("final06.extension_ball "):
            if job.mem:
                job = replace(
                    job,
                    cmd=f"research06.shared {job.name} {job.cmd}",
                    mem=CAP + RESERVE + 1536,
                    quiet=False,
                )
            yield job


def heartbeat():
    q = read(BATCH / "queue.json")
    with (BATCH / "monitor.log").open("a") as f:
        print(stamp(), q["active"], q["counts"], q["gpu"], file=f)


def main():
    steps = list(jobs())
    write(
        BATCH / "plan.json",
        {
            "order": [j.name for j in steps],
            "cap_MiB": CAP,
            "reserve_MiB": RESERVE,
            "monitor_seconds": 600,
        },
    )
    return execute(steps, directory=BATCH, publish=report, heartbeat=heartbeat)


if __name__ == "__main__":
    raise SystemExit(main())
