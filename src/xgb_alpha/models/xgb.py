"""Experiments 2 and 3: one pooled XGBoost model across all assets."""

from dataclasses import dataclass
from typing import Self

import polars as pl
import xgboost as xgb

from ..features.targets import TARGET


@dataclass
class XGBAlpha:
    feature_names: list[str]
    params: dict
    model: xgb.XGBRegressor | None = None
    fit_info: dict | None = None

    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> Self:
        train = train.drop_nulls([*self.feature_names, TARGET])
        validation = validation.drop_nulls([*self.feature_names, TARGET])
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(
            train.select(self.feature_names).to_numpy(),
            train.get_column(TARGET).to_numpy(),
            eval_set=[
                (
                    validation.select(self.feature_names).to_numpy(),
                    validation.get_column(TARGET).to_numpy(),
                )
            ],
            verbose=False,
        )
        self.fit_info = {
            "best_iteration": int(self.model.best_iteration),
            "best_validation_rmse": float(self.model.best_score),
            "train_rows": train.height,
            "validation_rows": validation.height,
        }
        return self

    def feature_importance(self) -> pl.DataFrame:
        """(feature, gain) importance of the fitted model."""
        return pl.DataFrame(
            {
                "feature": self.feature_names,
                "gain": self.model.feature_importances_,
            }
        ).with_columns(pl.col("gain").cast(pl.Float64))

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        # Nulls in features become NaN, which XGBoost handles natively.
        preds = self.model.predict(df.select(self.feature_names).to_numpy())
        return df.select("date", "barrid").with_columns(
            pl.Series("alpha", preds, dtype=pl.Float64)
        )
