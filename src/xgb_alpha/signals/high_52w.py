"""52-week high proximity: current level as a fraction of its 252-day maximum.

George & Hwang (2004) — how close a stock trades to its yearly high predicts
returns better than the raw momentum it is built from, because the high acts
as an anchor that traders under-react to. Bounded in (0, 1], 1.0 meaning the
stock is at a new high.

Built from the total-return index rather than the raw `price` column: `price`
is not split-adjusted, so an unadjusted 2-for-1 would read as a 50% drop from
the high.
"""

import polars as pl

from ._lib import TWELVE_MONTHS, date_range, price_index
from ..data import load_return_history
from .base import Signal

NAME = "high_52w"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    start, end = date_range(universe)
    index = price_index("return")
    return (
        load_return_history(start, end)
        .with_columns(index.alias("_index"))
        .select(
            "date",
            "barrid",
            (
                pl.col("_index")
                / pl.col("_index").rolling_max(TWELVE_MONTHS).over("barrid")
            ).alias(NAME),
        )
    )


SIGNAL = Signal(name=NAME, compute=_compute, direction=1)
