"""Dividend yield: the assets-table `yield` column.

Taken straight from the universe frame rather than via USSLOWL_DIVYILD so it
is the realized payout rather than a risk-model descriptor.
"""

import polars as pl

from ._lib import universe_column
from .base import Signal

NAME = "dividend_yield"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return universe_column(universe, "yield", NAME)


SIGNAL = Signal(name=NAME, compute=_compute, direction=1)
