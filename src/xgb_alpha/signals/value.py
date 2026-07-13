"""Value: BARRA VALUE style exposure (book-to-price).

USSLOWL_EARNYILD (earnings yield) is the drop-in alternative if preferred.
"""

import polars as pl

from ._lib import style_exposure
from .base import Signal

NAME = "value"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return style_exposure(universe, "USSLOWL_VALUE", NAME)


SIGNAL = Signal(name=NAME, compute=_compute)
