"""Guards on the five alpha models, on synthetic data with a known answer."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from xgb_alpha.features.targets import TARGET
from xgb_alpha.models import MODELS, resolve
from xgb_alpha.models.equal_weight import EqualWeightAlpha
from xgb_alpha.models.linear import LinearAlpha

FEATURES = ["x1", "x2"]
_RISK = 0.3  # the constant specific_risk _panel builds


def _panel(n_dates: int = 60, n_names: int = 50, seed: int = 0) -> pl.DataFrame:
    """A panel where the truth is exactly target = 2*x1 - 1*x2."""
    rng = np.random.default_rng(seed)
    rows = n_dates * n_names
    x1 = rng.standard_normal(rows)
    x2 = rng.standard_normal(rows)
    return pl.DataFrame(
        {
            # Built as a plain Python list so polars infers Date; np.repeat over
            # date objects would hand back an object-dtype array.
            "date": [
                dt.date(2020, 1, 1) + dt.timedelta(days=i // n_names)
                for i in range(rows)
            ],
            "barrid": [f"A{i % n_names}" for i in range(rows)],
            "x1": x1,
            "x2": x2,
            "specific_risk": np.full(rows, _RISK),
            TARGET: 2 * x1 - x2,
        }
    )


# ── equal_weight: Grinold-Kahn with an assumed IC ────────────────────────────

def test_equal_weight_is_the_grinold_formula_and_fits_nothing():
    df = _panel()
    model = EqualWeightAlpha(FEATURES, ic=0.05).fit(df, df)
    alpha = model.predict(df).get_column("alpha").to_numpy()
    expected = 0.05 * _RISK * df.select(FEATURES).to_numpy().mean(axis=1)
    assert np.allclose(alpha, expected)
    assert model.fit_info["fitted"] is False
    assert model.fit_info["ic"] == 0.05


def test_equal_weight_alpha_scales_with_specific_risk():
    """The per-name risk multiply is the only thing separating this baseline
    from a plain z-score average, so it gets its own guard."""
    df = _panel(n_dates=20, n_names=40)
    model = EqualWeightAlpha(FEATURES).fit(df, df)
    doubled = df.with_columns(pl.col("specific_risk").mul(2))
    base = model.predict(df).get_column("alpha").to_numpy()
    assert np.allclose(model.predict(doubled).get_column("alpha").to_numpy(), 2 * base)


def test_equal_weight_ic_only_rescales_and_never_reorders():
    """One shared IC is a global constant, so it cannot move the cross-section.

    This is why the 0.05 in config.toml never reaches the portfolio: the backtest
    recalibrates gamma to a fixed active risk, which removes any global scale.
    Pinned as a test so nobody later tunes `ic` expecting the book to change.
    """
    df = _panel(n_dates=10, n_names=30)
    small = EqualWeightAlpha(FEATURES, ic=0.05).fit(df, df).predict(df)
    large = EqualWeightAlpha(FEATURES, ic=0.50).fit(df, df).predict(df)
    a = small.get_column("alpha").to_numpy()
    b = large.get_column("alpha").to_numpy()
    assert np.allclose(b, 10 * a)
    assert np.array_equal(np.argsort(a), np.argsort(b))


def test_equal_weight_ignores_nulls_rather_than_dropping_the_name():
    df = _panel(n_dates=2, n_names=3).with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("x1")).alias("x1")
    )
    alpha = (
        EqualWeightAlpha(FEATURES, ic=0.05).fit(df, df).predict(df).get_column("alpha")
    )
    # scored on x2 alone
    assert alpha[0] == pytest.approx(0.05 * _RISK * df.get_column("x2")[0])
    assert alpha.null_count() == 0


# ── linear / linear_reg ──────────────────────────────────────────────────────

def test_linear_recovers_the_true_coefficients():
    df = _panel()
    model = LinearAlpha(FEATURES).fit(df, df)
    assert model.coefficients[0] == pytest.approx(2.0, abs=1e-8)
    assert model.coefficients[1] == pytest.approx(-1.0, abs=1e-8)
    assert model.intercept == pytest.approx(0.0, abs=1e-8)


def test_linear_recency_weighting_follows_the_recent_regime():
    # Sign of x1's effect flips halfway through. An unweighted fit averages the
    # two regimes toward zero; a short half-life must follow the recent one.
    df = _panel(n_dates=40, n_names=100)
    midpoint = df.get_column("date").unique().sort()[20]
    flipped = df.with_columns(
        pl.when(pl.col("date") < midpoint)
        .then(-2 * pl.col("x1") - pl.col("x2"))
        .otherwise(2 * pl.col("x1") - pl.col("x2"))
        .alias(TARGET)
    )
    unweighted = LinearAlpha(FEATURES, half_life_days=None).fit(flipped, flipped)
    recent = LinearAlpha(FEATURES, half_life_days=3).fit(flipped, flipped)
    assert abs(unweighted.coefficients[0]) < 0.5
    assert recent.coefficients[0] > 1.5


def test_ridge_frac_reads_as_a_shrinkage_factor():
    """ridge_frac shrinks coefficients by about 1 / (1 + ridge_frac).

    Exact for an orthogonal unit-variance design, which is what _panel builds --
    and the reason the knob is a fraction of training weight rather than an
    absolute is that only then does it mean the same thing at any sample size.
    """
    df = _panel(n_dates=60, n_names=100)
    plain = LinearAlpha(FEATURES, half_life_days=None).fit(df, df)
    shrunk = LinearAlpha(FEATURES, half_life_days=None, ridge_frac=1.0).fit(df, df)

    assert plain.fit_info["ridge_penalty"] == 0
    assert shrunk.fit_info["ridge_penalty"] == pytest.approx(df.height)
    assert np.allclose(shrunk.coefficients / plain.coefficients, 0.5, atol=0.02)


def test_ridge_does_not_penalize_the_intercept():
    # Shift the target by a constant. Under heavy shrinkage the slopes are
    # crushed toward zero, but the intercept must still carry the level -- a
    # penalized intercept would bias every forecast in the cross-section.
    df = _panel(n_dates=30, n_names=60).with_columns(pl.col(TARGET).add(5.0))
    shrunk = LinearAlpha(FEATURES, half_life_days=None, ridge_frac=100.0).fit(df, df)
    assert abs(shrunk.coefficients[0]) < 0.1  # slope crushed
    assert shrunk.intercept == pytest.approx(5.0, abs=0.2)  # level intact


def test_linear_reports_coefficients_and_ess_in_fit_info():
    df = _panel()
    info = LinearAlpha(FEATURES, half_life_days=10).fit(df, df).fit_info
    assert set(info["coefficients"]) == set(FEATURES)
    assert 0 < info["effective_sample_size"] < df.height
    assert info["half_life_days"] == 10


# ── registry-wide ────────────────────────────────────────────────────────────

def test_all_models_emit_the_alpha_contract():
    df = _panel(n_dates=12, n_names=30)
    from xgb_alpha.config import SampleWeightConfig

    for name in resolve(None):
        model = MODELS[name](FEATURES, SampleWeightConfig(half_life_days=5))
        alphas = model.fit(df, df).predict(df)
        assert alphas.columns == ["date", "barrid", "alpha"], name
        assert alphas.height == df.height, name
        assert alphas.get_column("alpha").is_finite().all(), name


def test_the_registry_is_the_five_models_the_docs_describe():
    assert list(MODELS) == [
        "equal_weight",
        "linear_reg",
        "linear",
        "xgb",
        "xgb_noreg",
    ]


def test_regularized_and_plain_variants_differ_only_in_shrinkage():
    """Each pair shares its recency weighting, so the comparison is clean."""
    from xgb_alpha.config import CONFIG, SampleWeightConfig

    weights = SampleWeightConfig(half_life_days=7)
    shrunk = MODELS["linear_reg"](FEATURES, weights)
    plain = MODELS["linear"](FEATURES, weights)
    assert shrunk.half_life_days == plain.half_life_days == 7
    assert shrunk.ridge_frac == CONFIG.linear.ridge_frac > 0
    assert plain.ridge_frac == 0

    assert MODELS["xgb"](FEATURES, weights).half_life_days == 7
    assert MODELS["xgb_noreg"](FEATURES, weights).half_life_days == 7


def test_xgb_resolves_regularization_against_training_weight():
    # The whole point of the fracs: the absolutes must scale with the sample,
    # because literal constants are inert at this data size.
    from xgb_alpha.models.xgb import XGBAlpha

    small = _panel(n_dates=10, n_names=20)
    large = _panel(n_dates=40, n_names=20)
    fits = [
        XGBAlpha(
            FEATURES,
            {"objective": "reg:squarederror", "n_estimators": 2, "max_depth": 2},
            min_child_weight_frac=0.01,
            reg_lambda_frac=0.01,
        )
        .fit(df, df)
        .fit_info
        for df in (small, large)
    ]
    assert fits[1]["min_child_weight"] == pytest.approx(4 * fits[0]["min_child_weight"])
    assert fits[1]["reg_lambda"] == pytest.approx(4 * fits[0]["reg_lambda"])


def test_resolve_rejects_unknown_model_names():
    with pytest.raises(SystemExit):
        resolve(["not_a_model"])
    assert resolve(None) == list(MODELS)
    assert resolve(["xgb", "linear"]) == ["linear", "xgb"]  # registry order
