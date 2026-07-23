"""Exponential recency weighting of training samples. Pure numpy/polars, no I/O.

Every fitted model (linear, linear_reg, xgb, xgb_noreg) weights its training
rows by ``0.5 ** (age / half_life)`` so recent regimes count for more — the
regularized and unregularized variants share it, so what separates each pair is
cross-signal shrinkage alone. The equal-weight baseline has nothing to fit and
is deliberately unaffected: it stays a parameter-free anchor.
"""

import numpy as np
import polars as pl


def recency_weights(dates: pl.Series, half_life_days: int | None) -> np.ndarray:
    """Per-row exponential decay weights, normalized to mean 1.

    Age is measured in *distinct trading dates* back from the most recent date
    in ``dates``, not in calendar days and not in row index. Two things depend
    on that:

    * Every asset on a given date gets the same weight. Weighting by row index
      would tilt toward dates with more names, and the BARRA universe grows over
      time, so that tilt would silently compound the recency tilt.
    * Calendar-day ages would weight the far side of a long holiday gap
      differently from an ordinary weekend.

    Normalizing to mean 1 matters for XGBoost specifically: ``min_child_weight``
    is a sum of hessians, which for squared error is the sum of sample weights,
    so unnormalized weights would silently rescale the constraint.

    ``half_life_days=None`` returns all ones (equal weighting).
    """
    n = len(dates)
    if half_life_days is None:
        return np.ones(n)
    if half_life_days <= 0:
        raise ValueError("half_life_days must be > 0 or None")

    unique = dates.unique().sort()
    age_by_date = pl.DataFrame(
        {
            "date": unique,
            "_age": np.arange(len(unique) - 1, -1, -1, dtype=np.float64),
        }
    )
    age = (
        pl.DataFrame({"date": dates})
        .join(age_by_date, on="date", how="left")
        .get_column("_age")
        .to_numpy()
    )
    weights = 0.5 ** (age / half_life_days)
    return weights / weights.mean()


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size, (sum w)^2 / sum w^2.

    Equals len(weights) under equal weighting and falls as the weights
    concentrate. Logged into every fold's diagnostics so an over-aggressive
    half-life is visible rather than inferred.
    """
    total = weights.sum()
    return float(total * total / np.square(weights).sum())
