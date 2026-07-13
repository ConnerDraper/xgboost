"""Worker: MVO backtest for one out-of-sample year (one array task per year).

The year is resolved from --year-index against the config-derived test-year
list, so array task IDs map to years without embedding them in the sbatch
script. Writes output/<experiment>/weights/<year>.parquet.
"""

import argparse

import polars as pl

from ..experiments import EXPERIMENTS, ExperimentSpec
from ..portfolio import run_backtest_parallel
from ..walkforward import generate_folds, test_years


def run(spec: ExperimentSpec, year_index: int, n_cpus: int) -> None:
    years = test_years(generate_folds(spec.data.years, spec.walkforward))
    year = years[year_index]
    in_year = pl.col("date").dt.year() == year

    universe = (
        pl.scan_parquet(spec.dataset_path)
        .select("date", "barrid", "predicted_beta")
        .filter(in_year)
        .collect()
    )
    alphas = (
        pl.scan_parquet(spec.alphas_dir / "*.parquet").filter(in_year).collect()
    )
    print(f"Year {year}: {alphas.height} alpha rows")

    weights = run_backtest_parallel(universe, alphas, spec.backtest, n_cpus)
    spec.weights_dir.mkdir(parents=True, exist_ok=True)
    out = spec.weights_dir / f"{year}.parquet"
    weights.write_parquet(out)
    print(f"Wrote weights -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    parser.add_argument("--year-index", type=int, required=True)
    parser.add_argument("--n-cpus", type=int, default=None)
    args = parser.parse_args()
    spec = EXPERIMENTS[args.experiment]
    run(spec, args.year_index, args.n_cpus or spec.backtest_slurm.cpus)


if __name__ == "__main__":
    main()
