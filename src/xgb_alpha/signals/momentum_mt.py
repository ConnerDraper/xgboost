"""Medium-term price momentum: cumulative return over t-3 to t-12 months.

The standard cross-sectional momentum anomaly window.
"""

import polars as pl

from ._lib import THREE_MONTHS, TWELVE_MONTHS, asset_momentum
from .base import Signal

NAME = "momentum_mt"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(
        universe,
        "return",
        window=TWELVE_MONTHS - THREE_MONTHS,
        skip=THREE_MONTHS,
        name=NAME,
    )


SIGNAL = Signal(name=NAME, compute=_compute)
