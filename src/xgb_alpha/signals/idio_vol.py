"""Idiosyncratic volatility: rolling 3-month standard deviation of BARRA
daily specific (residual) returns.

Raw value — the low-volatility anomaly implies a negative IC, which the linear
and XGBoost models both learn from data.
"""

import polars as pl

from ._lib import THREE_MONTHS, asset_volatility
from .base import Signal

NAME = "idio_vol"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return asset_volatility(
        universe, "specific_return", window=THREE_MONTHS, name=NAME
    )


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
