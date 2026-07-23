"""Forward-return targets. All leakage-sensitive shifting lives here."""

import polars as pl

from .cross_section import WINSOR_SIGMA, zscore

TARGET = "target"  # cross-sectionally z-scored — what every model fits on
TARGET_RAW = "target_raw"  # raw forward log return, kept for diagnostics


def forward_return(df: pl.DataFrame, horizon_days: int) -> pl.DataFrame:
    """Next-H-day forward cumulative log return per asset, as TARGET_RAW.

    At row t the target covers returns from t+1 through t+H, so features
    dated t never overlap the label window.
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
    return df.sort("barrid", "date").with_columns(fwd.alias(TARGET_RAW))


def build_target(
    df: pl.DataFrame,
    horizon_days: int,
    zscore_target: bool = True,
    winsor_sigma: float = WINSOR_SIGMA,
) -> pl.DataFrame:
    """Attach TARGET_RAW (forward return) and TARGET (what models fit on).

    With zscore_target the forward return is standardized across assets within
    each date, which is what makes every model comparable and every XGBoost
    regularization constant interpretable:

    * A raw daily return has std ~2%, so per-observation squared error is ~4e-4
      and any absolute penalty (reg_lambda, gamma, reg_alpha) is meaningless.
    * The cross-sectional dispersion of returns swings by an order of magnitude
      between calm years and 2008/2020. Unstandardized, squared-error loss is
      dominated by crisis days and the model spends its capacity there.
    * It aligns the fitted objective with the cross-sectional rank IC the models
      are actually judged on.

    The per-barrid forward shift happens first; standardization is per date,
    strictly after, so it cannot move information backwards in time.
    """
    df = forward_return(df, horizon_days)
    if not zscore_target:
        return df.with_columns(pl.col(TARGET_RAW).alias(TARGET))

    # zscore() fills nulls with 0, which is right for features but wrong for a
    # label: a row with no realized forward return (end of an asset's history)
    # must stay null so the models drop it instead of training on a fake zero.
    scored = zscore(
        df.select("date", "barrid", TARGET_RAW).with_columns(
            pl.col(TARGET_RAW).alias(TARGET)
        ),
        [TARGET],
        winsor_sigma,
    ).select(
        "date",
        "barrid",
        pl.when(pl.col(TARGET_RAW).is_null())
        .then(None)
        .otherwise(pl.col(TARGET))
        .alias(TARGET),
    )
    return df.join(scored, on=["date", "barrid"], how="left")
