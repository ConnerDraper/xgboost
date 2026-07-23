"""Short-term reversal: trailing one-month return.

Controls for liquidity and microstructure noise under daily rebalancing.
Stored positive; direction=-1 flips it, matching the reversal premium.
"""

import polars as pl

from ._lib import ONE_MONTH, asset_momentum
from .base import Signal

NAME = "reversal_st"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(universe, "return", window=ONE_MONTH, skip=0, name=NAME)


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
