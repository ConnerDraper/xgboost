"""Size: log market capitalization, straight from the universe frame.

direction=+1 — large caps outperform in this universe. That inverts the
textbook small-cap premium, and it is set from measurement rather than theory:
over the pre-test window (2010-2015, 1509 dates) log market cap has a mean
forward rank IC of +0.0210 with t = +5.29. The size premium has been weak or
absent since the 1980s, and the BARRA universe is large-cap tilted to begin
with, so this is the expected sign here rather than a surprise.

Measured on 2010-2015 only, which strictly precedes the first test year (2016),
so the choice does not leak into the reported out-of-sample results.
"""

import polars as pl

from .base import Signal

NAME = "size"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    return universe.select("date", "barrid", pl.col("market_cap").log().alias(NAME))


SIGNAL = Signal(name=NAME, compute=_compute, direction=1)
