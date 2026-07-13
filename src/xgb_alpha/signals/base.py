"""Signal contract. One signal per module in this package."""

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Signal:
    """A raw (un-normalized) signal.

    name
        Column name the signal produces.
    compute
        Takes the universe frame keyed (date, barrid) and returns a frame
        with exactly the columns (date, barrid, <name>). Return raw values;
        cross-sectional z-scoring happens later in features.cross_section.
    """

    name: str
    compute: Callable[[pl.DataFrame], pl.DataFrame]
