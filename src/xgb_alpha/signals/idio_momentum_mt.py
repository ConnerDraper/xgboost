"""Medium-term idiosyncratic momentum (t-3 to t-12 months): residual
momentum over the standard anomaly window.
"""

import polars as pl

from ._lib import THREE_MONTHS, TWELVE_MONTHS, asset_momentum
from .base import Signal

NAME = "idio_momentum_mt"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_momentum(
        universe,
        "specific_return",
        window=TWELVE_MONTHS - THREE_MONTHS,
        skip=THREE_MONTHS,
        name=NAME,
    )


SIGNAL = Signal(name=NAME, compute=_compute)
