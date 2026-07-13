"""Dataset assembly: universe + signals -> model-ready frame.

Shared by all experiments; the FeatureConfig decides the shape.
"""

import polars as pl

from . import signals
from .config import FeatureConfig
from .features.cross_section import zscore
from .features.targets import forward_return
from .features.windows import stack_lags


def build_dataset(
    universe: pl.DataFrame, config: FeatureConfig
) -> tuple[pl.DataFrame, list[str]]:
    """Join signals onto the universe, z-score them cross-sectionally, stack
    lags if configured, and attach the forward-return target.

    Returns the frame and the list of model feature columns.
    """
    df = universe.join(
        signals.compute_signals(universe), on=["date", "barrid"], how="left"
    )
    df = zscore(df, signals.signal_names())
    if config.lookback_days > 1:
        df, feature_names = stack_lags(
            df, signals.signal_names(), config.lookback_days
        )
    else:
        feature_names = signals.signal_names()
    return forward_return(df, config.horizon_days), feature_names
