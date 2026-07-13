"""Signal registry: one module per signal.

To add a signal:
1. Copy _template.py to <signal_name>.py and implement it.
2. Import it below and append its SIGNAL to SIGNALS.
"""

import polars as pl

from .base import Signal
from .factor_momentum_ind_mt import SIGNAL as factor_momentum_ind_mt
from .factor_momentum_ind_st import SIGNAL as factor_momentum_ind_st
from .factor_momentum_style import SIGNAL as factor_momentum_style
from .idio_momentum_mt import SIGNAL as idio_momentum_mt
from .idio_momentum_st import SIGNAL as idio_momentum_st
from .idio_vol import SIGNAL as idio_vol
from .market_beta import SIGNAL as market_beta
from .momentum_mt import SIGNAL as momentum_mt
from .momentum_st import SIGNAL as momentum_st
from .quality import SIGNAL as quality
from .reversal_st import SIGNAL as reversal_st
from .size import SIGNAL as size
from .value import SIGNAL as value

SIGNALS: list[Signal] = [
    # 1. Systematic price momentum
    momentum_st,
    momentum_mt,
    reversal_st,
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
    quality,
    # 5. Risk controls
    market_beta,
]


def signal_names() -> list[str]:
    return [s.name for s in SIGNALS]


def compute_signals(universe: pl.DataFrame) -> pl.DataFrame:
    """Join every registered signal onto the (date, barrid) spine."""
    if not SIGNALS:
        raise ValueError("No signals registered in xgb_alpha.signals.SIGNALS")
    out = universe.select("date", "barrid")
    for signal in SIGNALS:
        out = out.join(signal.compute(universe), on=["date", "barrid"], how="left")
    return out
