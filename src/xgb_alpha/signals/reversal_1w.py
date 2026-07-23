"""One-week reversal: cumulative return over the trailing 5 trading days.

The strongest short-horizon effect available to a daily-rebalanced book
(Lehmann 1990, Lo & MacKinlay 1990) — liquidity provision gets paid as last
week's losers bounce. Stored positive; direction=-1 flips it.
"""

import polars as pl

from ._lib import ONE_WEEK, asset_momentum
from .base import Signal

NAME = "reversal_1w"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(universe, "return", window=ONE_WEEK, skip=0, name=NAME)


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
