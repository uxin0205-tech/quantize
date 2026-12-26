"""Retry the memory-limited smoke test only with a free device."""

import time
from dataclasses import replace

from final06.coordinate_queue import compute_pids, plan
from final06.queue import execute, stamp

from .light import STAGE, monitor


def main():
    dest = STAGE / "retry"
    job = replace(plan()[0], quiet=True)
    assert job.name == "pilot"
    while compute_pids():
        print(stamp(), "waiting for exclusive pilot", flush=True)
        time.sleep(30)
    return execute([job], directory=dest, heartbeat=lambda: monitor(dest))


if __name__ == "__main__":
    raise SystemExit(main())
