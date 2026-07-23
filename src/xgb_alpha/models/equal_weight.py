"""Baseline: the fund's production alpha — Grinold-Kahn with an assumed IC.

Per signal s, alpha_{s,i} = IC * idio_vol_i * z_{s,i}; the name's alpha is then
the mean of its per-signal alphas.

Nothing is fitted. IC is an *assumption* (CONFIG.equal_weight.ic), not an
estimate, so there are no parameters to overfit, no recency weighting and no
fold-to-fold variation beyond the signals themselves. That is the point: it is
the fixed reference every fitted model has to beat.

Only coherent because every feature is direction-adjusted upstream — averaging
z-scores whose signs disagree would cancel real edge.

Worth knowing what the single shared IC costs: with one IC for every signal,
both the IC and the 1/N of the mean are global constants, and the backtest
recalibrates gamma per date to a fixed active risk, so neither survives into the
portfolio. The only thing this does that a plain z-score average would not is
the per-name multiply by specific risk — which is exactly the Grinold-Kahn
score-to-residual-return step. Per-signal ICs would change the blend; one shared
IC cannot.
"""

from dataclasses import dataclass
from typing import Self

import polars as pl


@dataclass
class EqualWeightAlpha:
    feature_names: list[str]
    ic: float = 0.05
    fit_info: dict | None = None

    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> Self:
        self.fit_info = {
            "n_features": len(self.feature_names),
            "ic": self.ic,
            "fitted": False,
        }
        return self

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        # Spelled out as the mean of the per-signal Grinold alphas rather than
        # the algebraically identical ic * risk * mean(z), so the formula in
        # models.md reads straight off the code.
        per_signal = [
            pl.col(name).mul(self.ic).mul(pl.col("specific_risk"))
            for name in self.feature_names
        ]
        # mean_horizontal ignores nulls, so a name missing one signal is scored
        # on the rest rather than dropped.
        return df.select(
            "date",
            "barrid",
            pl.mean_horizontal(per_signal).alias("alpha"),
        )
