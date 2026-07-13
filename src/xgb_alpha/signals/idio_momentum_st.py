"""Short-term idiosyncratic momentum (t-0 to t-3 months): trailing
cumulative BARRA specific return, isolating firm-specific trends from
market and sector beta.
"""

import polars as pl

from ._lib import THREE_MONTHS, asset_momentum
from .base import Signal

NAME = "idio_momentum_st"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(
        universe, "specific_return", window=THREE_MONTHS, skip=0, name=NAME
    )


SIGNAL = Signal(name=NAME, compute=_compute)
