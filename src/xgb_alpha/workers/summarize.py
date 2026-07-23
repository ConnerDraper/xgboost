"""Worker: the report. One table, one chart, across every model with weights.

Writes output/summary.csv and output/comparison.png and prints the table
(visible in the SLURM log). Nothing else.
"""

import argparse

import polars as pl

from ..evaluation import build_summary, plot_comparison
from ..log import log
from ..models import resolve
from ..spec import RUN, RunSpec


def run(spec: RunSpec, model_names: list[str] | None = None) -> None:
    models = [
        name
        for name in resolve(model_names)
        if any(spec.weights_dir(name).glob("*.parquet"))
    ]
    if not models:
        raise SystemExit(f"No model has weights under {spec.output_dir / 'weights'}")
    log(f"summarizing: {models}")

    named_weights = {
        name: pl.read_parquet(spec.weights_dir(name) / "*.parquet").sort(
            "date", "barrid"
        )
        for name in models
    }
    named_alphas = {
        name: pl.read_parquet(spec.alphas_dir(name) / "*.parquet")
        for name in models
        if any(spec.alphas_dir(name).glob("*.parquet"))
    }
    security_returns = (
        pl.scan_parquet(spec.dataset_path).select("date", "barrid", "return").collect()
    )

    summary, returns = build_summary(
        named_weights, named_alphas, security_returns, spec.features.horizon_days
    )
    summary.write_csv(spec.summary_path)
    plot_comparison(returns, spec.chart_path, models)

    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print("\n=== Model comparison ===")
        print(summary)
    print(f"\nTable -> {spec.summary_path}")
    print(f"Chart -> {spec.chart_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="", help="comma-separated (default: all)")
    args = parser.parse_args()
    run(RUN, [m for m in args.models.split(",") if m])


if __name__ == "__main__":
    main()
