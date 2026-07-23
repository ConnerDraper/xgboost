"""AlphaModel protocol: the only thing walkforward and the workers depend on."""

from typing import Protocol, Self

import polars as pl

ALPHA_COLUMNS = ["date", "barrid", "alpha"]


class AlphaModel(Protocol):
    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> Self:
        """Fit on the train window. validation is for early stopping and may be ignored."""
        ...

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """Return exactly (date, barrid, alpha) for the input rows."""
        ...
