"""One pooled, heavily regularized XGBoost model across all assets."""

from dataclasses import dataclass
from typing import Self

import polars as pl
import xgboost as xgb

from ..features.sample_weights import effective_sample_size, recency_weights
from ..features.targets import TARGET


@dataclass
class XGBAlpha:
    feature_names: list[str]
    params: dict
    half_life_days: int | None = None
    # Fractions of total training weight, resolved to absolutes at fit time.
    # See _resolve_scaled_params for why these cannot be constants.
    min_child_weight_frac: float = 0.0
    reg_lambda_frac: float = 0.0
    model: xgb.XGBRegressor | None = None
    fit_info: dict | None = None

    def _resolve_scaled_params(self, total_weight: float) -> dict:
        """Turn the sample-size-relative regularization knobs into absolutes.

        XGBoost's min_child_weight and reg_lambda are both in *sum over the
        leaf* units: a leaf's value is -G / (H + reg_lambda) where H is the sum
        of hessians in that leaf, which for squared error is just its weighted
        row count. Training folds here hold ~3.8M rows (3000 names x 252 days x
        5 years), so at max_depth=3 a leaf holds several hundred thousand rows.
        A literal reg_lambda of 5 shrinks such a leaf by 0.002% and a
        min_child_weight of 100 can never bind — both are inert at this scale,
        which is exactly the trap this method exists to avoid.

        Expressing them as fractions of total training weight keeps the
        constraint meaningful if the universe, the date range or the half-life
        changes.
        """
        params = dict(self.params)
        if self.min_child_weight_frac:
            params["min_child_weight"] = total_weight * self.min_child_weight_frac
        if self.reg_lambda_frac:
            params["reg_lambda"] = total_weight * self.reg_lambda_frac
        return params

    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> Self:
        train = train.drop_nulls([*self.feature_names, TARGET])
        validation = validation.drop_nulls([*self.feature_names, TARGET])

        weights = recency_weights(train.get_column("date"), self.half_life_days)
        params = self._resolve_scaled_params(float(weights.sum()))

        self.model = xgb.XGBRegressor(**params)
        self.model.fit(
            train.select(self.feature_names).to_numpy(),
            train.get_column(TARGET).to_numpy(),
            sample_weight=weights,
            eval_set=[
                (
                    validation.select(self.feature_names).to_numpy(),
                    validation.get_column(TARGET).to_numpy(),
                )
            ],
            verbose=False,
        )
        # best_iteration/best_score only exist when early stopping is configured.
        # The run always configures it; guard so an ablation without it still fits.
        early_stopped = params.get("early_stopping_rounds") is not None
        self.fit_info = {
            "best_iteration": (
                int(self.model.best_iteration) if early_stopped else None
            ),
            "n_estimators": params.get("n_estimators"),
            "best_validation_rmse": (
                float(self.model.best_score) if early_stopped else None
            ),
            "train_rows": train.height,
            "validation_rows": validation.height,
            "half_life_days": self.half_life_days,
            "effective_sample_size": effective_sample_size(weights),
            # The resolved absolutes, so it is checkable after the fact whether
            # the regularization was actually binding.
            "min_child_weight": params.get("min_child_weight"),
            "reg_lambda": params.get("reg_lambda"),
            "feature_gain": {
                name: float(gain)
                for name, gain in zip(
                    self.feature_names, self.model.feature_importances_
                )
            },
        }
        return self

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        # Nulls in features become NaN, which XGBoost handles natively.
        preds = self.model.predict(df.select(self.feature_names).to_numpy())
        return df.select("date", "barrid").with_columns(
            pl.Series("alpha", preds, dtype=pl.Float64)
        )
