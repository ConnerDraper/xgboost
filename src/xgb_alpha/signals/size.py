"""Size: log market capitalization, straight from the universe frame.

Raw value — the small-cap premium implies a negative IC, learned from data.
"""

import polars as pl

from .base import Signal

NAME = "size"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return universe.select("date", "barrid", pl.col("market_cap").log().alias(NAME))


SIGNAL = Signal(name=NAME, compute=_compute)
