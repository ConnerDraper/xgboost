"""Dataset assembly: universe + signals -> model-ready frame.

One dataset serves every model, so they differ only in how they map features
to alpha.
"""

import polars as pl

from . import signals
from .config import FeatureConfig
from .features.cross_section import zscore
from .features.targets import TARGET, build_target
from .log import log


def build_dataset(
    universe: pl.DataFrame, config: FeatureConfig
) -> tuple[pl.DataFrame, list[str]]:
    """Join signals onto the universe, orient and z-score them, and attach the
    forward-return target.

    Returns the frame and the list of model feature columns.
    """
    df = universe.join(
        signals.compute_signals(universe), on=["date", "barrid"], how="left"
    )
    feature_names = signals.signal_names()
    log(f"winsorized cross-sectional z-score of {len(feature_names)} signals")
    df = zscore(df, feature_names, config.winsor_sigma)
    log(
        f"attaching {config.horizon_days}-day forward-return target "
        f"(z-scored={config.zscore_target})"
    )
    df = build_target(
        df, config.horizon_days, config.zscore_target, config.winsor_sigma
    )
    return df, feature_names


def signal_ic_table(df: pl.DataFrame, feature_names: list[str]) -> pl.DataFrame:
    """Per-signal mean cross-sectional rank IC against the target.

    The safety valve on the a priori Signal.direction settings. Every row
    should be positive once direction is applied; a negative one is either a
    wrong sign or a signal with no edge, and either way it wants a look before
    the results are trusted. Purely diagnostic — nothing consumes it, so it
    cannot leak into a fit.
    """
    ranked = df.drop_nulls(TARGET).with_columns(
        [pl.col(c).rank().over("date").alias(c) for c in feature_names]
        + [pl.col(TARGET).rank().over("date").alias(TARGET)]
    )
    per_date = ranked.group_by("date").agg(
        pl.corr(c, TARGET).alias(c) for c in feature_names
    )
    directions = signals.directions()
    return pl.DataFrame(
        {
            "signal": feature_names,
            "direction": [directions.get(c, 1) for c in feature_names],
            "mean_rank_ic": [
                per_date.get_column(c).mean() for c in feature_names
            ],
            "ic_ir": [
                (per_date.get_column(c).mean() or 0.0)
                / (per_date.get_column(c).std() or float("inf"))
                * (252**0.5)
                for c in feature_names
            ],
        }
    ).sort("mean_rank_ic", descending=True)
