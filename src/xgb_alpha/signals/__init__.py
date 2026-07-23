"""Signal registry: one module per signal.

To add a signal:
1. Copy _template.py to <signal_name>.py and implement it.
2. Import it below and append its SIGNAL to SIGNALS.
"""

import polars as pl

from ..log import log
from .base import Signal
from .dividend_yield import SIGNAL as dividend_yield
from .earnings_yield import SIGNAL as earnings_yield
from .factor_momentum_ind_mt import SIGNAL as factor_momentum_ind_mt
from .factor_momentum_ind_st import SIGNAL as factor_momentum_ind_st
from .factor_momentum_style import SIGNAL as factor_momentum_style
from .high_52w import SIGNAL as high_52w
from .idio_momentum_mt import SIGNAL as idio_momentum_mt
from .idio_momentum_st import SIGNAL as idio_momentum_st
from .idio_vol import SIGNAL as idio_vol
from .illiquidity import SIGNAL as illiquidity
from .long_term_reversal import SIGNAL as long_term_reversal
from .market_beta import SIGNAL as market_beta
from .momentum_mt import SIGNAL as momentum_mt
from .momentum_st import SIGNAL as momentum_st
from .quality import SIGNAL as quality
from .reversal_1w import SIGNAL as reversal_1w
from .reversal_st import SIGNAL as reversal_st
from .size import SIGNAL as size
from .total_vol import SIGNAL as total_vol
from .turnover import SIGNAL as turnover
from .value import SIGNAL as value

SIGNALS: list[Signal] = [
    # 1. Systematic price momentum
    momentum_st,
    momentum_mt,
    reversal_1w,
    reversal_st,
    long_term_reversal,
    high_52w,
    # 2. BARRA factor momentum
    factor_momentum_style,
    factor_momentum_ind_st,
    factor_momentum_ind_mt,
    # 3. Idiosyncratic factors
    idio_vol,
    idio_momentum_st,
    idio_momentum_mt,
    # 4. Traditional risk premia
    size,
    value,
    earnings_yield,
    dividend_yield,
    quality,
    # 5. Risk and liquidity
    market_beta,
    total_vol,
    turnover,
    illiquidity,
]


def signal_names() -> list[str]:
    return [s.name for s in SIGNALS]


def directions() -> dict[str, int]:
    return {s.name: s.direction for s in SIGNALS}


def compute_signals(universe: pl.DataFrame) -> pl.DataFrame:
    """Join every registered signal onto the (date, barrid) spine, oriented so
    that high always means "expected to outperform".

    The direction flip lives here rather than in the signal modules so there is
    exactly one mechanism for it. It commutes with the downstream z-score, which
    is affine with positive scale, so applying it before normalization is exact.
    """
    if not SIGNALS:
        raise ValueError("No signals registered in xgb_alpha.signals.SIGNALS")
    out = universe.select("date", "barrid")
    for signal in SIGNALS:
        log(f"signal {signal.name}: computing")
        out = out.join(signal.compute(universe), on=["date", "barrid"], how="left")
        if signal.direction == -1:
            out = out.with_columns(pl.col(signal.name).neg())
        log(
            f"signal {signal.name}: done (direction {signal.direction:+d}, "
            f"{out.get_column(signal.name).null_count()} nulls / {out.height} rows)"
        )
    return out
