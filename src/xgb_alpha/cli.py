"""Command-line entry point.

    xgb-alpha run [--models a,b]              # full pipeline in-process (debugging)
    xgb-alpha submit [--models a,b]           # queue the whole pipeline on SLURM
    xgb-alpha submit --dry-run                # print sbatch scripts, submit nothing
    xgb-alpha summarize [--models a,b]        # rebuild the table + chart from weights
    xgb-alpha status                          # show queued/running SLURM jobs

`submit` queues a four-stage DAG chained with --dependency=afterok:

    prepare (1 job) -> train (array, 1 task per model x fold) -> backtest
    (array, 1 task per model x year) -> summarize (1 job)

It reads no data and returns in seconds — model, fold and year counts derive
from config — so you can log off immediately; SLURM emails on completion or
failure.
"""

import argparse
import sys

from . import slurm
from .models import model_names, resolve
from .spec import RUN, RunSpec
from .walkforward import generate_folds, test_years
from .workers import backtest, prepare, summarize, train


def run_local(spec: RunSpec, models: list[str], n_cpus: int) -> None:
    folds = generate_folds(spec.data.years, spec.walkforward)
    years = test_years(folds)
    prepare.run(spec)
    for model in models:
        for i in range(len(folds)):
            train.run(spec, model, i)
        for year in years:
            backtest.run(spec, model, year, n_cpus)
    summarize.run(spec, models)


def submit_dag(spec: RunSpec, models: list[str], dry_run: bool) -> None:
    folds = generate_folds(spec.data.years, spec.walkforward)
    if not folds:
        raise SystemExit("Not enough years in DataConfig for a single fold")
    years = test_years(folds)
    model_list = ",".join(models)
    exe = sys.executable

    def job_command(module: str, extra: str = "") -> str:
        return f"{exe} -m xgb_alpha.workers.{module}{extra}"

    prepare_id = slurm.submit(
        slurm.SlurmJob(
            name="xgba_prepare",
            command=job_command("prepare"),
            config=spec.prepare_slurm,
            log_dir=spec.logs_dir,
        ),
        dry_run,
    ) or "<prepare_jobid>"

    train_id = slurm.submit(
        slurm.SlurmJob(
            name="xgba_train",
            command=job_command(
                "train", f" --models {model_list} --task $SLURM_ARRAY_TASK_ID"
            ),
            config=spec.train_slurm,
            log_dir=spec.logs_dir,
            array_size=len(models) * len(folds),
            dependency=prepare_id,
        ),
        dry_run,
    ) or "<train_jobid>"

    backtest_id = slurm.submit(
        slurm.SlurmJob(
            name="xgba_backtest",
            command=job_command(
                "backtest", f" --models {model_list} --task $SLURM_ARRAY_TASK_ID"
            ),
            config=spec.backtest_slurm,
            log_dir=spec.logs_dir,
            array_size=len(models) * len(years),
            dependency=train_id,
        ),
        dry_run,
    ) or "<backtest_jobid>"

    summarize_id = slurm.submit(
        slurm.SlurmJob(
            name="xgba_summarize",
            command=job_command("summarize", f" --models {model_list}"),
            config=spec.summarize_slurm,
            log_dir=spec.logs_dir,
            dependency=backtest_id,
        ),
        dry_run,
    )

    if dry_run:
        return
    print("\nSubmitted pipeline:")
    print(f"  prepare   {prepare_id}   (1 job)")
    print(f"  train     {train_id}   ({len(models)} models x {len(folds)} folds)")
    print(
        f"  backtest  {backtest_id}   ({len(models)} models x {len(years)} years: "
        f"{years[0]}-{years[-1]})"
    )
    print(f"  summarize {summarize_id}   (1 job)")
    print(f"\nModels: {model_list}")
    print(f"Logs: {spec.logs_dir}")
    print("Monitor with: squeue --me")
    print("Safe to log off — SLURM runs the chain and emails on completion/failure.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="xgb-alpha", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_models(p):
        p.add_argument(
            "--models",
            default="",
            help=f"comma-separated (default: all of {','.join(model_names())})",
        )
        return p

    run_parser = add_models(sub.add_parser("run", help="run the full pipeline in-process"))
    run_parser.add_argument("--n-cpus", type=int, default=4)

    submit_parser = add_models(sub.add_parser("submit", help="queue the pipeline on SLURM"))
    submit_parser.add_argument("--dry-run", action="store_true")

    add_models(sub.add_parser("summarize", help="rebuild the table and chart"))

    sub.add_parser("status", help="show queued/running SLURM jobs")

    args = parser.parse_args()
    models = resolve([m for m in getattr(args, "models", "").split(",") if m])

    if args.command == "run":
        run_local(RUN, models, args.n_cpus)
    elif args.command == "submit":
        submit_dag(RUN, models, args.dry_run)
    elif args.command == "summarize":
        summarize.run(RUN, models)
    elif args.command == "status":
        slurm.show_queue("xgba_")


if __name__ == "__main__":
    main()
