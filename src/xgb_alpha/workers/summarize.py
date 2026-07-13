"""Worker: gather per-year weights and produce performance tables + charts.

Writes CSVs to output/<experiment>/tables/, PNGs to charts/, and prints the
tables (visible in the SLURM log).
"""

import argparse

import polars as pl

from ..evaluation import (
    alpha_ics,
    make_charts,
    make_ic_chart,
    plot_feature_importance,
    print_summary,
    summarize,
)
from ..experiments import EXPERIMENTS, ExperimentSpec


def run(spec: ExperimentSpec) -> None:
    weights = pl.read_parquet(spec.weights_dir / "*.parquet").sort("date", "barrid")
    tables = summarize(weights)

    alphas = pl.read_parquet(spec.alphas_dir / "*.parquet")
    security_returns = (
        pl.scan_parquet(spec.dataset_path).select("date", "barrid", "return").collect()
    )
    tables["alpha_ics"] = alpha_ics(alphas, security_returns, spec.features.horizon_days)

    spec.tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(spec.tables_dir / f"{name}.csv")

    make_charts(weights, spec.charts_dir, spec.name)
    make_ic_chart(tables["alpha_ics"], spec.charts_dir, spec.name)

    importance_files = sorted(spec.importance_dir.glob("fold_*.csv"))
    if importance_files:
        mean_importance = (
            pl.concat(pl.read_csv(f) for f in importance_files)
            .group_by("feature")
            .agg(pl.col("gain").mean())
        )
        plot_feature_importance(mean_importance, spec.charts_dir, spec.name)

    print_summary(spec.name, tables)
    print(f"\nTables written to {spec.tables_dir}")
    print(f"Charts written to {spec.charts_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    args = parser.parse_args()
    run(EXPERIMENTS[args.experiment])


if __name__ == "__main__":
    main()
