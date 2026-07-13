"""Short-term reversal: negative of the trailing one-month return.

Negated so higher = expected bounce-back, matching the reversal premium.
Controls for liquidity and microstructure noise under daily rebalancing.
"""

import polars as pl

from ._lib import ONE_MONTH, asset_momentum
from .base import Signal

NAME = "reversal_st"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(
        universe, "return", window=ONE_MONTH, skip=0, name=NAME
    ).with_columns(pl.col(NAME).neg())


SIGNAL = Signal(name=NAME, compute=_compute)
