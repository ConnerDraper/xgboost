"""Lagged feature stacking for experiment 3. Pure polars, no I/O."""

import polars as pl


def stack_lags(
    df: pl.DataFrame, columns: list[str], lookback_days: int
) -> tuple[pl.DataFrame, list[str]]:
    """Append lag-1 .. lag-(W-1) copies of each column, per asset.

    Raw daily values stay as separate features (no averaging across the
    window) so the model sees trajectories. Returns the widened frame and
    the full feature-name list (originals + lags).
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")
    lag_names = [
        f"{c}_lag{lag}" for c in columns for lag in range(1, lookback_days)
    ]
    lagged = [
        pl.col(c).shift(lag).over("barrid").alias(f"{c}_lag{lag}")
        for c in columns
        for lag in range(1, lookback_days)
    ]
    return df.sort("barrid", "date").with_columns(lagged), columns + lag_names
