"""Amihud illiquidity: 21-day mean of |return| per dollar traded.

Amihud (2002) — the price impact of a dollar of volume. The textbook premium
runs the other way (illiquid names should be paid for their illiquidity), but
that is a small- and micro-cap effect, and this universe is large-cap tilted.
Measured over the pre-test window (2010-2015, 1509 dates) the raw signal has a
mean forward rank IC of -0.0209 with t = -5.00, so direction=-1 and it reads as
a liquidity premium: liquid names outperform.

Near-duplicate of `size` in this universe (its IC is -0.0210, t = -5.29), so
the two carry close to the same bet. That double-counts in the parameter-free
equal_weight composite; the fitted models handle the collinearity themselves.

Measured on 2010-2015 only, which strictly precedes the first test year (2016),
so the choice does not leak into the reported out-of-sample results.

Log-transformed before it leaves this module. Raw Amihud is a power law
spanning ~10 orders of magnitude; without the log, winsorizing would leave the
entire distribution squashed against one clip bound instead of spread across it.
"""

import polars as pl

from ._lib import ONE_MONTH, dollar_volume, liquidity_frame
from .base import Signal

NAME = "illiquidity"

# Guards log(0) on a name whose whole window traded without moving.
_EPSILON = 1e-20

# Non-trading days are common enough that requiring a full 21 observations
# would null out three weeks of signal around each one. Half the window is
# plenty for a mean.
_MIN_SAMPLES = ONE_MONTH // 2


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    traded = dollar_volume("price", "daily_volume")
    # A zero-volume day gives 0/0, which is NaN rather than inf, so guarding
    # only the infinities leaves NaN behind — and NaN propagates through
    # rolling_mean and then through the cross-sectional moments downstream.
    # Null it explicitly and let min_samples carry the window.
    impact = (
        pl.when(traded > 0)
        .then(pl.col("return").abs() / traded)
        .otherwise(None)
    )
    return liquidity_frame(universe).select(
        "date",
        "barrid",
        impact.rolling_mean(ONE_MONTH, min_samples=_MIN_SAMPLES)
        .over("barrid")
        .add(_EPSILON)
        .log()
        .alias(NAME),
    )


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
