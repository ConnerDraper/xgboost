"""Forward-return targets. All leakage-sensitive shifting lives here."""

import polars as pl

TARGET = "target"


def forward_return(df: pl.DataFrame, horizon_days: int) -> pl.DataFrame:
    """Next-H-day forward cumulative log return per asset.

    At row t the target covers returns from t+1 through t+H, so features
    dated t never overlap the label window. horizon_days=1 is the
    next-day-return target (experiment 2).
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    fwd = (
        pl.col("return")
        .log1p()
        .rolling_sum(horizon_days)
        .shift(-horizon_days)
        .over("barrid")
    )
    return df.sort("barrid", "date").with_columns(fwd.alias(TARGET))
