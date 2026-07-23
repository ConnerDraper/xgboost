"""Tiny progress logger for long-running jobs.

Every line carries elapsed wall time and peak RSS so SLURM logs show where
time and memory go — and how close a job is to its --mem limit before an
OOM kill. Always flushes, so output survives abrupt kills.
"""

import resource
import time

_START = time.monotonic()


def log(message: str) -> None:
    elapsed = time.monotonic() - _START
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{elapsed:8.1f}s | peak {peak_gb:5.1f}G] {message}", flush=True)
