"""Market beta: BARRA historical beta (realized covariance with the
benchmark), straight from the universe frame.

Risk control — verifies the optimizer does not drift into unintended
market-exposure regimes.
"""

import polars as pl

from .base import Signal

NAME = "market_beta"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return universe.select(
        "date", "barrid", pl.col("historical_beta").alias(NAME)
    )


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
