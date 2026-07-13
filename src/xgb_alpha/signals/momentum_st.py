"""Short-term price momentum: cumulative return over t-0 to t-3 months.

Adapts quickly to structural breaks under daily rebalancing.
"""

import polars as pl

from ._lib import THREE_MONTHS, asset_momentum
from .base import Signal

NAME = "momentum_st"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(universe, "return", window=THREE_MONTHS, skip=0, name=NAME)


SIGNAL = Signal(name=NAME, compute=_compute)
