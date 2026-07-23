"""Long-horizon momentum, from the BARRA LTREVRSL style exposure.

Taken from the BARRA exposure rather than cumulated from returns because the
window is ~5 years and data.PAD_DAYS only pads ~1.1 years of history.

A high exposure means a past long-term *loser*: verified on 2018-06 that
corr(LTREVRSL, past-3y return) = -0.50, against corr(MOMENTUM, past-3y) = +0.69.

De Bondt & Thaler (1985) says those losers should outperform, which would make
this +1. They did not over the pre-test window: the raw exposure has a mean
forward rank IC of -0.0056 with t = -4.33 over 2010-2015 (1509 dates). So
direction=-1 and the oriented signal is long-horizon *momentum* — multi-year
winners kept winning. Note the module name describes the BARRA descriptor being
read, not the premium being harvested.

Measured on 2010-2015 only, which strictly precedes the first test year (2016),
so the choice does not leak into the reported out-of-sample results.
"""

import polars as pl

from ._lib import style_exposure
from .base import Signal

NAME = "long_term_reversal"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return style_exposure(universe, "USSLOWL_LTREVRSL", NAME)


SIGNAL = Signal(name=NAME, compute=_compute, direction=-1)
