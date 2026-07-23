"""Cross-sectional normalization. Pure polars, no I/O."""

import polars as pl

WINSOR_SIGMA = 3.0
# median +/- MAD * this estimates the std of a normal sample.
_MAD_TO_SIGMA = 1.4826


def _safe_divide(numerator: pl.Expr, scale: pl.Expr) -> pl.Expr:
    """numerator / scale, or 0 where the scale is degenerate.

    A date with one name, or a signal that is constant across the cross-section,
    has a null or zero scale. Without this guard that becomes inf/NaN and
    poisons every downstream mean.
    """
    return (
        pl.when(scale.is_null() | (scale == 0))
        .then(pl.lit(0.0))
        .otherwise(numerator / scale)
    )


def _robust_score(column: str) -> pl.Expr:
    """(x - median) / (1.4826 * MAD) within each date.

    Median and MAD are used rather than mean and std because this is the pass
    whose output gets clipped: an outlier must not be allowed to set the scale
    it is then measured against. With mean/std a single 1e6 value inflates the
    std enough that its own z-score lands inside the clip bound, and the
    winsorization silently does nothing.

    Falls back to the ordinary std when MAD is 0, which happens when more than
    half the cross-section shares one value (a sparse or heavily-rounded signal).
    """
    centered = pl.col(column) - pl.col(column).median().over("date")
    mad = centered.abs().median().over("date") * _MAD_TO_SIGMA
    return (
        pl.when(mad.is_null() | (mad == 0))
        .then(_safe_divide(centered, pl.col(column).std().over("date")))
        .otherwise(centered / mad)
    )


def _standardize(column: str) -> pl.Expr:
    """(x - mean) / std within each date."""
    centered = pl.col(column) - pl.col(column).mean().over("date")
    return _safe_divide(centered, pl.col(column).std().over("date"))


def zscore(
    df: pl.DataFrame, columns: list[str], winsor_sigma: float = WINSOR_SIGMA
) -> pl.DataFrame:
    """Winsorized cross-sectional z-score of each column, within each date.

    Three passes per date: robustly score on median/MAD, clip to
    +/- winsor_sigma, then standardize the clipped values to mean 0 / std 1.
    Raw momentum, size and dollar-volume signals are fat-tailed enough that a
    handful of names would otherwise set the moments for the whole
    cross-section.

    Nulls are excluded from every median/mean/scale (polars skips them) and
    filled with 0 only at the very end, so a missing signal contributes nothing
    rather than reading as an extreme observation.
    """
    if winsor_sigma <= 0:
        raise ValueError("winsor_sigma must be > 0")
    return (
        # NaN -> null up front, and it must be up front: polars' median/mean/std
        # skip nulls but *propagate* NaN, so a single NaN anywhere in a date's
        # cross-section turns that date's moments NaN and wipes out every name
        # on it. Sanitizing here makes a NaN behave like any other missing
        # observation instead of silently destroying the date.
        df.with_columns(pl.col(c).fill_nan(None) for c in columns)
        .with_columns(_robust_score(c).alias(c) for c in columns)
        .with_columns(pl.col(c).clip(-winsor_sigma, winsor_sigma) for c in columns)
        .with_columns(_standardize(c).alias(c) for c in columns)
        .with_columns(pl.col(c).fill_nan(None).fill_null(0.0) for c in columns)
    )
