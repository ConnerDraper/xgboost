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
    weights (date, barrid, weight).

    With a target active risk set there is no sequential calibrating optimizer
    in sf_quant, so this falls back to the parallel path with one worker."""
    if config.target_active_risk is not None:
        return run_backtest_parallel(universe, alphas, config, n_cpus=1)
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
    (callers pre-filter the frames to a single year).

    When ``config.target_active_risk`` is set, gamma is calibrated per date to
    that annualized active risk (``active_weights=True`` treats the beta-neutral
    book as its own active weights, so no benchmark is needed). The returned
    frame carries the calibrated ``gamma`` and realized ``active_risk`` columns
    alongside the weights; ``active_risk`` is persisted by the backtest worker
    because the summary reports it as evidence that risk parity actually held
    rather than assuming it did."""
    data = _attach_alphas(universe, alphas)
    if config.target_active_risk is not None:
        return sfb.dynamic_backtest_parallel(
            data=data,
            constraints=[sfo.ZeroBeta()],
            initial_gamma=config.gamma,
            target_active_risk=config.target_active_risk,
            n_cpus=n_cpus,
            active_weights=True,
        )
    return sfb.backtest_parallel(
        data=data,
        constraints=[sfo.ZeroBeta()],
        gamma=config.gamma,
        n_cpus=n_cpus,
    )
