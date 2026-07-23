"""Recency-weighted least squares on the signal z-scores.

Two registry entries share this class and differ only in ``ridge_frac``:
``linear`` is plain OLS (no shrinkage across signals) and ``linear_reg`` shrinks
the coefficients toward zero. Both weight training rows by the same EWMA recency
decay, so the pair isolates cross-signal shrinkage and nothing else.

The linear reference point between the parameter-free baseline and the models
that can express interactions. Whatever xgb earns over this is the value of
nonlinearity; whatever it earns over equal_weight is the value of fitting at all.
"""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
import polars as pl

from ..features.sample_weights import effective_sample_size, recency_weights
from ..features.targets import TARGET

# Guards XtWX against a perfectly collinear pair of signals. Features are
# z-scored so conditioning is otherwise fine and this never binds in practice.
_RIDGE = 1e-8


@dataclass
class LinearAlpha:
    feature_names: list[str]
    half_life_days: int | None = None
    # Ridge penalty as a fraction of total training weight; see fit().
    ridge_frac: float = 0.0
    coefficients: np.ndarray | None = None
    intercept: float = 0.0
    fit_info: dict | None = field(default=None)

    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> Self:
        """Weighted least squares via the normal equations.

        Solves (XtWX) b = XtWy directly rather than calling lstsq: XtWX is only
        (k+1)x(k+1), while lstsq would take an SVD of the full ~3.8M x 22 design
        matrix and materialize several hundred MB to reach the same answer.
        """
        train = train.drop_nulls([*self.feature_names, TARGET])
        x = train.select(self.feature_names).to_numpy()
        y = train.get_column(TARGET).to_numpy()
        w = recency_weights(train.get_column("date"), self.half_life_days)

        design = np.column_stack([np.ones(len(x)), x])
        weighted = design * w[:, None]
        gram = design.T @ weighted
        gram[np.diag_indices_from(gram)] += _RIDGE

        # Ridge expressed as a fraction of total training weight, for exactly
        # the reason xgb's reg_lambda is: the gram is a sum over ~3.8M weighted
        # rows, so a literal lambda of 5 would shrink nothing at all.
        # recency_weights normalizes to mean 1, so sum(w) is the row count, and
        # because the features are z-scored each gram diagonal sits near sum(w)
        # too — which makes ridge_frac read directly as a shrinkage factor of
        # roughly 1 / (1 + ridge_frac).
        penalty = self.ridge_frac * float(w.sum())
        if penalty:
            # Index 0 is the intercept and is never penalized: shrinking it
            # biases the whole cross-section, and against a z-scored target it
            # belongs near 0 on its own merits.
            interior = np.arange(1, gram.shape[0])
            gram[interior, interior] += penalty

        beta = np.linalg.solve(gram, weighted.T @ y)

        self.intercept = float(beta[0])
        self.coefficients = beta[1:]
        self.fit_info = {
            "train_rows": train.height,
            "validation_rows": validation.height,
            "half_life_days": self.half_life_days,
            "effective_sample_size": effective_sample_size(w),
            "ridge_frac": self.ridge_frac,
            # The resolved absolute, so it is checkable after the fact whether
            # the shrinkage was actually binding.
            "ridge_penalty": penalty,
            "intercept": self.intercept,
            # Which signals get positive weight is one of the more interesting
            # outputs of the whole run, so it goes into the diagnostics JSON.
            "coefficients": dict(
                zip(self.feature_names, (float(c) for c in self.coefficients))
            ),
        }
        return self

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        contributions = [
            pl.col(name).fill_null(0.0).mul(float(coefficient))
            for name, coefficient in zip(self.feature_names, self.coefficients)
        ]
        return df.select(
            "date",
            "barrid",
            pl.sum_horizontal(contributions).add(self.intercept).alias("alpha"),
        )
