"""Earnings yield: BARRA EARNYILD style exposure (E/P and forecast E/P).

The second leg of value. `value` is book-to-price, which is a stock measure;
earnings yield is a flow measure and the two disagree often enough on the same
name that both are worth carrying.
"""

import polars as pl

from ._lib import style_exposure
from .base import Signal

NAME = "earnings_yield"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return style_exposure(universe, "USSLOWL_EARNYILD", NAME)


SIGNAL = Signal(name=NAME, compute=_compute, direction=1)
