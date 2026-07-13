"""Command-line entry point.

    xgb-alpha run <experiment>              # full pipeline in-process (debugging)
    xgb-alpha submit <experiment>           # queue the whole pipeline on SLURM
    xgb-alpha submit <experiment> --dry-run # print sbatch scripts, submit nothing
    xgb-alpha summarize <experiment>        # recompute tables/charts from weights
    xgb-alpha compare [experiments...]      # cross-experiment report (default: all)
    xgb-alpha status [experiment]           # show queued/running SLURM jobs

`submit` queues a four-stage DAG chained with --dependency=afterok:

    prepare (1 job) -> train (array, 1 task/fold) -> backtest (array, 1
    task/year) -> summarize (1 job)

It reads no data and returns in seconds — fold counts and years derive from
config — so you can log off immediately; SLURM emails on completion/failure.
"""

import argparse
import sys

import polars as pl

from . import evaluation, slurm
from .experiments import COMPARISON_DIR, EXPERIMENTS, ExperimentSpec
from .walkforward import generate_folds, test_years
from .workers import backtest, prepare, summarize, train


def run_local(spec: ExperimentSpec, n_cpus: int) -> None:
    folds = generate_folds(spec.data.years, spec.walkforward)
    prepare.run(spec)
    for i in range(len(folds)):
        train.run(spec, i)
    for j in range(len(test_years(folds))):
        backtest.run(spec, j, n_cpus)
    summarize.run(spec)


def submit_dag(spec: ExperimentSpec, dry_run: bool) -> None:
    folds = generate_folds(spec.data.years, spec.walkforward)
    if not folds:
        raise SystemExit("Not enough years in DataConfig for a single fold")
    years = test_years(folds)
    exe = sys.executable

    def job_command(module: str, extra: str = "") -> str:
        return f"{exe} -m xgb_alpha.workers.{module} --experiment {spec.name}{extra}"

    prepare_id = slurm.submit(
        slurm.SlurmJob(
            name=f"{spec.name}_prepare",
            command=job_command("prepare"),
            config=spec.prepare_slurm,
            log_dir=spec.logs_dir,
        ),
        dry_run,
    ) or "<prepare_jobid>"

    train_id = slurm.submit(
        slurm.SlurmJob(
            name=f"{spec.name}_train",
            command=job_command("train", " --fold $SLURM_ARRAY_TASK_ID"),
            config=spec.train_slurm,
            log_dir=spec.logs_dir,
            array_size=len(folds),
            dependency=prepare_id,
        ),
        dry_run,
    ) or "<train_jobid>"

    backtest_id = slurm.submit(
        slurm.SlurmJob(
            name=f"{spec.name}_backtest",
            command=job_command("backtest", " --year-index $SLURM_ARRAY_TASK_ID"),
            config=spec.backtest_slurm,
            log_dir=spec.logs_dir,
            array_size=len(years),
            dependency=train_id,
        ),
        dry_run,
    ) or "<backtest_jobid>"

    summarize_id = slurm.submit(
        slurm.SlurmJob(
            name=f"{spec.name}_summarize",
            command=job_command("summarize"),
            config=spec.summarize_slurm,
            log_dir=spec.logs_dir,
            dependency=backtest_id,
        ),
        dry_run,
    )

    if dry_run:
        return
    print(f"\nSubmitted {spec.name} pipeline:")
    print(f"  prepare   {prepare_id}   (1 job)")
    print(f"  train     {train_id}   ({len(folds)} folds)")
    print(f"  backtest  {backtest_id}   ({len(years)} years: {years[0]}-{years[-1]})")
    print(f"  summarize {summarize_id}   (1 job)")
    print(f"\nLogs: {spec.logs_dir}")
    print("Monitor with: squeue --me")
    print("Safe to log off — SLURM runs the chain and emails on completion/failure.")


def compare(experiment_names: list[str]) -> None:
    """Cross-experiment report from whatever results exist on disk."""
    unknown = set(experiment_names) - set(EXPERIMENTS)
    if unknown:
        raise SystemExit(f"Unknown experiments: {sorted(unknown)}; available: {list(EXPERIMENTS)}")
    specs = [
        EXPERIMENTS[name]
        for name in (experiment_names or EXPERIMENTS)
        if any(EXPERIMENTS[name].weights_dir.glob("*.parquet"))
    ]
    if not specs:
        print("Nothing to compare: no experiment has weights in output/.")
        return
    print(f"Comparing: {[s.name for s in specs]}")

    named_weights = {
        spec.name: pl.read_parquet(spec.weights_dir / "*.parquet").sort("date", "barrid")
        for spec in specs
    }
    returns = evaluation.multi_returns(named_weights)
    summary = evaluation.make_comparison(returns, COMPARISON_DIR)
    summary.write_csv(COMPARISON_DIR / "returns_summary.csv")
    print("\n=== Returns summary ===")
    print(summary)

    named_alphas = {
        spec.name: pl.read_parquet(spec.alphas_dir / "*.parquet")
        for spec in specs
        if any(spec.alphas_dir.glob("*.parquet"))
    }
    named_ics = {
        spec.name: evaluation.alpha_ics(
            named_alphas[spec.name],
            pl.scan_parquet(spec.dataset_path)
            .select("date", "barrid", "return")
            .collect(),
            spec.features.horizon_days,
        )
        for spec in specs
        if spec.name in named_alphas and spec.dataset_path.exists()
    }
    if named_ics:
        ic_table = evaluation.ic_summary(named_ics)
        ic_table.write_csv(COMPARISON_DIR / "ic_summary.csv")
        print("\n=== Alpha IC summary ===")
        print(ic_table)

    if len(named_alphas) >= 2:
        matrix = evaluation.alpha_rank_correlation(named_alphas)
        matrix.write_csv(COMPARISON_DIR / "alpha_correlation.csv")
        evaluation.plot_alpha_correlation(matrix, COMPARISON_DIR)
        print("\n=== Alpha rank correlation ===")
        print(matrix)

    print(f"\nComparison artifacts written to {COMPARISON_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="xgb-alpha", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run the full pipeline in-process")
    run_parser.add_argument("experiment", choices=list(EXPERIMENTS))
    run_parser.add_argument("--n-cpus", type=int, default=4)

    submit_parser = sub.add_parser("submit", help="queue the pipeline on SLURM")
    submit_parser.add_argument("experiment", choices=list(EXPERIMENTS))
    submit_parser.add_argument("--dry-run", action="store_true")

    summarize_parser = sub.add_parser(
        "summarize", help="recompute tables and charts from existing weights"
    )
    summarize_parser.add_argument("experiment", choices=list(EXPERIMENTS))

    compare_parser = sub.add_parser(
        "compare", help="cross-experiment report from existing results"
    )
    # no choices= here: argparse rejects the empty default when nargs="*"
    compare_parser.add_argument("experiments", nargs="*", default=[])

    status_parser = sub.add_parser("status", help="show queued/running SLURM jobs")
    status_parser.add_argument(
        "experiment", nargs="?", choices=list(EXPERIMENTS), default=None
    )

    args = parser.parse_args()

    if args.command == "run":
        run_local(EXPERIMENTS[args.experiment], args.n_cpus)
    elif args.command == "submit":
        submit_dag(EXPERIMENTS[args.experiment], args.dry_run)
    elif args.command == "summarize":
        summarize.run(EXPERIMENTS[args.experiment])
    elif args.command == "compare":
        compare(args.experiments)
    elif args.command == "status":
        slurm.show_queue(args.experiment)


if __name__ == "__main__":
    main()
