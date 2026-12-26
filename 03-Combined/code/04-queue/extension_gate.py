import os

from final06.coordinate_queue import compute_pids


def require_idle():
    if set(compute_pids()) - {os.getpid()}:
        raise RuntimeError("GPU timing requires the device to be idle")
