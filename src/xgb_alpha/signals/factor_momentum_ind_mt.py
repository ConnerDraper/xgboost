"""Medium-term industry factor momentum (t-3 to t-12 months): macro-driven
sector trends, z-scored across industries so the signal is relative.
"""

import polars as pl

from ._lib import INDUSTRY_FACTORS, THREE_MONTHS, TWELVE_MONTHS, factor_momentum
from .base import Signal

NAME = "factor_momentum_ind_mt"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return factor_momentum(
        universe,
        INDUSTRY_FACTORS,
        window=TWELVE_MONTHS - THREE_MONTHS,
        skip=THREE_MONTHS,
        name=NAME,
        cross_sectional=True,
    )


SIGNAL = Signal(name=NAME, compute=_compute)
