"""Cluster boundary module: sbatch script generation and submission.

The only place the codebase talks to SLURM, mirroring how data.py is the
only place it talks to sf_quant.data. Pattern follows sf-backtester
(SlurmConfig -> generated array script -> sbatch via subprocess),
generalized so the same mechanism drives every pipeline stage.
"""

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import BYU_EMAIL, DATA_ROOT, DATABASE, SlurmConfig


@dataclass(frozen=True)
class SlurmJob:
    name: str
    command: str  # worker invocation; may reference $SLURM_ARRAY_TASK_ID
    config: SlurmConfig
    log_dir: Path
    array_size: int | None = None  # None = single job
    dependency: str | None = None  # prior job id -> afterok chaining


def generate_sbatch(job: SlurmJob) -> str:
    # %A/%a = array job/task id; %j = plain job id
    log_pattern = "%x_%A_%a" if job.array_size is not None else "%x_%j"
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job.name}",
        f"#SBATCH --output={job.log_dir}/{log_pattern}.out",
        f"#SBATCH --error={job.log_dir}/{log_pattern}.err",
        f"#SBATCH --cpus-per-task={job.config.cpus}",
        f"#SBATCH --mem={job.config.mem}",
        f"#SBATCH --time={job.config.time}",
        f"#SBATCH --mail-user={BYU_EMAIL}",
        f"#SBATCH --mail-type={job.config.mail_type}",
    ]
    if job.array_size is not None:
        lines.append(
            f"#SBATCH --array=0-{job.array_size - 1}%{job.config.max_concurrent}"
        )
    if job.dependency is not None:
        # afterok on an array job id waits for ALL of its tasks to succeed.
        lines.append(f"#SBATCH --dependency=afterok:{job.dependency}")
        # Without this, a failed parent leaves this job pending forever.
        lines.append("#SBATCH --kill-on-invalid-dep=yes")
    lines += [
        "",
        "export MPLBACKEND=Agg",   # compute nodes are headless
        "export PYTHONUNBUFFERED=1",  # keep prints even if the task is killed
        # sf_quant data env for every process, including spawned Ray workers
        f"export ROOT={DATA_ROOT}",
        f"export DATABASE={DATABASE}",
        f"srun {job.command}",
        "",
    ]
    return "\n".join(lines)


def submit(job: SlurmJob, dry_run: bool = False) -> str | None:
    """Submit a job and return its SLURM job id, or print the script and
    return None when dry_run."""
    script = generate_sbatch(job)
    if dry_run:
        print("=" * 60)
        print(f"DRY RUN — would submit '{job.name}':")
        print("=" * 60)
        print(script)
        return None

    job.log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False) as f:
        f.write(script)
        script_path = f.name
    try:
        result = subprocess.run(
            ["sbatch", "--parsable", script_path],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        os.unlink(script_path)
    # --parsable prints "<jobid>" (or "<jobid>;<cluster>")
    return result.stdout.strip().split(";")[0]


def show_queue(name_prefix: str | None = None) -> None:
    """Print the user's SLURM queue, optionally filtered by job-name prefix."""
    result = subprocess.run(
        ["squeue", "--me", "--format=%.12i %.34j %.10T %.12M %.20R"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.splitlines()
    if name_prefix and lines:
        lines = [lines[0]] + [l for l in lines[1:] if name_prefix in l]
    print("\n".join(lines) if len(lines) > 1 else "No matching jobs in queue.")
