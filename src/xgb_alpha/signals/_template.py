"""Template for a new signal.

Copy this file to <signal_name>.py, implement _compute, then register the
module's SIGNAL in signals/__init__.py. The compute function receives the
universe frame (date, barrid, return, specific_risk, predicted_beta, ...) and
must return exactly (date, barrid, <NAME>) with raw values in their natural
direction — no z-scoring and no sign flip.

Set direction=-1 on the Signal if high raw values predict *low* forward
returns (as with size, volatility, beta and turnover); compute_signals applies
it. Do not negate inside _compute.
"""

import polars as pl

from .base import Signal

NAME = "my_signal"


def _compute(universe: pl.DataFrame) -> pl.DataFrame:
    # Example — 12-1 momentum from the universe's own return column:
    # return universe.sort("barrid", "date").select(
    #     "date",
    #     "barrid",
    #     pl.col("return").log1p().rolling_sum(230).shift(21).over("barrid").alias(NAME),
    # )
    #
    # Or pull a precomputed signal from sf_quant:
    # import sf_quant.data as sfd
    # return sfd.load_signals(start=..., end=..., names=[NAME])
    raise NotImplementedError


SIGNAL = Signal(name=NAME, compute=_compute)
