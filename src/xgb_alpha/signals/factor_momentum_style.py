"""Style factor momentum: time-series (absolute) momentum on BARRA style
factor returns over an 11-1 month window, mapped to assets via exposures.

Allocates toward style factors with positive recent vol-scaled returns; not
z-scored across factors, so the tilt is absolute rather than relative.
"""

import polars as pl

from ._lib import ONE_MONTH, STYLE_FACTORS, TWELVE_MONTHS, factor_momentum
from .base import Signal

NAME = "factor_momentum_style"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return factor_momentum(
        universe,
        STYLE_FACTORS,
        window=TWELVE_MONTHS - ONE_MONTH,
        skip=ONE_MONTH,
        name=NAME,
        cross_sectional=False,
    )


SIGNAL = Signal(name=NAME, compute=_compute)
