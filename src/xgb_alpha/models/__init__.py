"""Model registry: every alpha model the run compares, keyed by name.

Each factory takes the feature-name list and the run's SampleWeightConfig and
returns a fresh, unfitted model satisfying the AlphaModel protocol.

Ordered from least to most flexible, which is also the order they appear in the
report. The two fitted families each contribute a shrunk and an unshrunk
variant, and both variants of a family share the same EWMA recency weighting —
so within a pair the only thing that changes is shrinkage across signals, and
the ladder reads: fixed baseline -> shrunk linear -> OLS -> shrunk trees ->
free trees.
"""

from collections.abc import Callable

from ..config import CONFIG, SampleWeightConfig
from .base import AlphaModel
from .equal_weight import EqualWeightAlpha
from .linear import LinearAlpha
from .xgb import XGBAlpha

ModelFactory = Callable[[list[str], SampleWeightConfig], AlphaModel]

MODELS: dict[str, ModelFactory] = {
    "equal_weight": lambda features, weights: EqualWeightAlpha(
        features, ic=CONFIG.equal_weight.ic
    ),
    "linear_reg": lambda features, weights: LinearAlpha(
        features,
        half_life_days=weights.half_life_days,
        ridge_frac=CONFIG.linear.ridge_frac,
    ),
    "linear": lambda features, weights: LinearAlpha(
        features, half_life_days=weights.half_life_days
    ),
    "xgb": lambda features, weights: XGBAlpha(
        features,
        CONFIG.xgb.params,
        half_life_days=weights.half_life_days,
        min_child_weight_frac=CONFIG.xgb.min_child_weight_frac,
        reg_lambda_frac=CONFIG.xgb.reg_lambda_frac,
    ),
    "xgb_noreg": lambda features, weights: XGBAlpha(
        features,
        CONFIG.xgb_noreg.params,
        half_life_days=weights.half_life_days,
        min_child_weight_frac=CONFIG.xgb_noreg.min_child_weight_frac,
        reg_lambda_frac=CONFIG.xgb_noreg.reg_lambda_frac,
    ),
}


def model_names() -> list[str]:
    return list(MODELS)


def resolve(names: list[str] | None) -> list[str]:
    """Validate a user-supplied model list, defaulting to all of them."""
    if not names:
        return model_names()
    unknown = set(names) - set(MODELS)
    if unknown:
        raise SystemExit(
            f"Unknown models: {sorted(unknown)}; available: {model_names()}"
        )
    return [name for name in model_names() if name in set(names)]
