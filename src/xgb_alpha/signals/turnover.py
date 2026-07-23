"""Share turnover: 60-day average dollar volume relative to market cap.

Datar, Naik & Radcliffe (1998) — high-turnover names underperform, so
direction is -1. Read as a proxy for speculative attention and disagreement.

Log-transformed before it leaves this module: dollar volume spans six orders of
magnitude across the universe and is roughly log-normal, so the log is what the
downstream z-score should see.
"""

import polars as pl

from ._lib import dollar_volume, liquidity_frame
from .base import Signal

NAME = "turnover"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return liquidity_frame(universe).select(
        "date",
        "barrid",
        (dollar_volume("price", "average_daily_volume_60") / pl.col("market_cap"))
        .log()
        .alias(NAME),
    )


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
