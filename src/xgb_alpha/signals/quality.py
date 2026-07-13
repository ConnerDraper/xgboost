"""Quality: BARRA PROFIT style exposure (profitability).

USSLOWL_EARNQLTY (earnings quality) is the drop-in alternative if preferred.
"""

import polars as pl

from ._lib import style_exposure
from .base import Signal

NAME = "quality"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return style_exposure(universe, "USSLOWL_PROFIT", NAME)


SIGNAL = Signal(name=NAME, compute=_compute)
