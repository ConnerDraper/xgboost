"""Short-term industry factor momentum (t-0 to t-3 months): sector rotation
and capital flows, z-scored across industries so the signal is relative.
"""

import polars as pl

from ._lib import INDUSTRY_FACTORS, THREE_MONTHS, factor_momentum
from .base import Signal

NAME = "factor_momentum_ind_st"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return factor_momentum(
        universe,
        INDUSTRY_FACTORS,
        window=THREE_MONTHS,
        skip=0,
        name=NAME,
        cross_sectional=True,
    )


SIGNAL = Signal(name=NAME, compute=_compute)
