"""Boundary module: attach alphas and run the sf_quant backtester."""

import polars as pl
import sf_quant.backtester as sfb
import sf_quant.optimizer as sfo

from .config import BacktestConfig


def _attach_alphas(universe: pl.DataFrame, alphas: pl.DataFrame) -> pl.DataFrame:
    """Inner join restricts the backtest to dates the alpha frame covers
    (the out-of-sample test windows), so every experiment is evaluated on
    identical dates."""
    return universe.join(alphas, on=["date", "barrid"], how="inner").drop_nulls(
        "alpha"
    )


def run_backtest(
    universe: pl.DataFrame, alphas: pl.DataFrame, config: BacktestConfig
) -> pl.DataFrame:
    """Sequential backtest over the full alpha frame. Returns daily optimal
    weights (date, barrid, weight)."""
    return sfb.backtest_sequential(
        data=_attach_alphas(universe, alphas),
        constraints=[sfo.ZeroBeta()],
        gamma=config.gamma,
    )


def run_backtest_parallel(
    universe: pl.DataFrame,
    alphas: pl.DataFrame,
    config: BacktestConfig,
    n_cpus: int,
) -> pl.DataFrame:
    """Ray-parallel backtest — used by SLURM workers, one job per year
    (callers pre-filter the frames to a single year)."""
    return sfb.backtest_parallel(
        data=_attach_alphas(universe, alphas),
        constraints=[sfo.ZeroBeta()],
        gamma=config.gamma,
        n_cpus=n_cpus,
    )
