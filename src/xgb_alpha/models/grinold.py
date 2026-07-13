"""Experiment 1: alpha = IC x sigma_idio x z, summed across signals."""

from dataclasses import dataclass, field
from typing import Self

import polars as pl

from ..features.targets import TARGET


@dataclass
class GrinoldAlpha:
    signal_names: list[str]
    ics: dict[str, float] = field(default_factory=dict)

    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> Self:
        # IC per signal, estimated on the training window only.
        clean = train.drop_nulls([*self.signal_names, TARGET])
        self.ics = {
            name: clean.select(pl.corr(name, TARGET)).item()
            for name in self.signal_names
        }
        return self

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        contributions = [
            pl.col(name).mul(self.ics[name]).mul(pl.col("specific_risk"))
            for name in self.signal_names
        ]
        return df.select(
            "date", "barrid", pl.sum_horizontal(contributions).alias("alpha")
        )
