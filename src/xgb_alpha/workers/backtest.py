"""Worker: MVO backtest for one (model, out-of-sample year) pair.

The SLURM backtest array is flat over models x years; --task resolves to a
pair against the config-derived test-year list, so array task IDs map to
years without embedding them in the sbatch script.

Writes output/weights/<model>/<year>.parquet.
"""

import argparse

import polars as pl

from ..log import log
from ..models import MODELS, resolve
from ..portfolio import run_backtest_parallel
from ..spec import RUN, RunSpec
from ..walkforward import generate_folds, test_years


def task_grid(spec: RunSpec, models: list[str]) -> list[tuple[str, int]]:
    """(model, year) for every backtest task, in array order."""
    years = test_years(generate_folds(spec.data.years, spec.walkforward))
    return [(model, year) for model in models for year in years]


def run(spec: RunSpec, model_name: str, year: int, n_cpus: int) -> None:
    in_year = pl.col("date").dt.year() == year
    log(f"{model_name} year {year}: loading alphas + universe")

    universe = (
        pl.scan_parquet(spec.dataset_path)
        .select("date", "barrid", "predicted_beta")
        .filter(in_year)
        .collect()
    )
    alphas = (
        pl.scan_parquet(spec.alphas_dir(model_name) / "*.parquet")
        .filter(in_year)
        .collect()
    )
    log(f"year {year}: {alphas.height} alpha rows, running MVO with {n_cpus} cpus")

    weights = run_backtest_parallel(universe, alphas, spec.backtest, n_cpus)

    # The calibrating optimizer returns per-date gamma/active_risk. Keep
    # active_risk on the frame: the summary reports its mean per model as the
    # evidence that every model really did run at the same tracking error.
    columns = ["date", "barrid", "weight"]
    if "active_risk" in weights.columns:
        ar = weights.select("date", "active_risk").unique()
        log(
            f"year {year}: active risk mean={ar['active_risk'].mean():.4f} "
            f"target={spec.backtest.target_active_risk} "
            f"(min={ar['active_risk'].min():.4f} max={ar['active_risk'].max():.4f})"
        )
        columns.append("active_risk")
    weights = weights.select(columns)

    weights_dir = spec.weights_dir(model_name)
    weights_dir.mkdir(parents=True, exist_ok=True)
    out = weights_dir / f"{year}.parquet"
    weights.write_parquet(out)
    log(f"wrote weights -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, help="index into the flat model x year grid")
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--year", type=int)
    parser.add_argument("--models", default="", help="comma-separated, for --task")
    parser.add_argument("--n-cpus", type=int, default=None)
    args = parser.parse_args()

    if args.task is not None:
        models = resolve([m for m in args.models.split(",") if m])
        model_name, year = task_grid(RUN, models)[args.task]
    elif args.model is not None and args.year is not None:
        model_name, year = args.model, args.year
    else:
        parser.error("pass --task, or both --model and --year")
    run(RUN, model_name, year, args.n_cpus or RUN.backtest_slurm.cpus)


if __name__ == "__main__":
    main()
