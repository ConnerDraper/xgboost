"""Signal contract. One signal per module in this package."""

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Signal:
    """A raw (un-normalized) signal and the a priori sign of its premium.

    name
        Column name the signal produces.
    compute
        Takes the universe frame keyed (date, barrid) and returns a frame
        with exactly the columns (date, barrid, <name>). Return raw values in
        their natural direction; both the sign flip and cross-sectional
        z-scoring happen downstream.
    direction
        +1 if high raw values predict high forward returns, -1 if they predict
        low ones (size, volatility, beta and turnover all carry negative
        premia). Applied in compute_signals, never inside a signal module, so
        there is exactly one mechanism for it.

        This is set from theory rather than fitted. The linear and xgb models
        all learn signs from data anyway, so direction exists for the
        equal_weight baseline, which is only coherent if every input already
        points the same way — averaging z-scores whose signs disagree cancels
        real edge.
        prepare writes signal_ic.csv so a wrong a priori sign is visible.
    """

    name: str
    compute: Callable[[pl.DataFrame], pl.DataFrame]
    direction: int = 1

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError(
                f"{self.name}: direction must be +1 or -1, got {self.direction}"
            )
