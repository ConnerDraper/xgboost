"""Total volatility: BARRA predicted total risk.

The low-volatility anomaly (Ang et al. 2006) — high-vol names underperform, so
direction is -1. Complements `idio_vol`, which is a 3-month *realized* std of
specific returns: this one is the risk model's forward-looking *total* estimate,
so it carries the factor component and reacts faster to regime change.
"""

import polars as pl

from ._lib import universe_column
from .base import Signal

NAME = "total_vol"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return universe_column(universe, "total_risk", NAME)


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
