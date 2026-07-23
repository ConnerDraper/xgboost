"""Guards on config.toml loading.

The shipped file must parse and agree with what the code and docs assume; a
malformed or partial one must fail loudly rather than silently falling back to
defaults and changing what a run does.
"""

import datetime as dt

import pytest

from xgb_alpha.config import CONFIG, CONFIG_PATH, load


def test_shipped_config_parses():
    assert CONFIG_PATH.exists()
    config = load()
    assert isinstance(config.data.start, dt.date)
    assert config.data.start < config.data.end


def test_purge_days_covers_the_target_horizon():
    # A purge shorter than the horizon lets a forward-looking label overlap the
    # next window, which is leakage.
    assert CONFIG.walkforward.purge_days >= CONFIG.features.horizon_days


def test_walkforward_window_fits_the_date_range():
    window = (
        CONFIG.walkforward.train_years
        + CONFIG.walkforward.validation_years
        + CONFIG.walkforward.test_years
    )
    assert len(CONFIG.data.years) >= window, "not enough years for a single fold"


def test_regularization_fracs_are_fractions():
    assert 0 <= CONFIG.xgb.min_child_weight_frac < 1
    assert 0 <= CONFIG.xgb.reg_lambda_frac < 1


def test_xgb_params_carry_no_absolute_leaf_scale_constants():
    """min_child_weight and reg_lambda must come from the fracs, not [xgb.params].

    Setting them literally is the trap the fracs exist to avoid: at ~3.8M
    training rows a leaf holds hundreds of thousands, so a constant of 5 or 100
    is silently inert. A literal here would also be overwritten at fit time,
    which would be worse than useless — it would look configured and do nothing.
    """
    assert "min_child_weight" not in CONFIG.xgb.params
    assert "reg_lambda" not in CONFIG.xgb.params


def test_early_stopping_is_configured():
    # The real regularizer; XGBAlpha reports best_iteration only when it is set.
    assert CONFIG.xgb.params.get("early_stopping_rounds")


def test_baseline_and_ridge_knobs_are_sane():
    assert CONFIG.equal_weight.ic > 0
    # linear_reg is only worth running if it actually shrinks.
    assert CONFIG.linear.ridge_frac > 0


def test_xgb_noreg_is_actually_unregularized():
    """The foil only earns its slot if it really is unconstrained.

    Its *literal* reg_lambda is meaningful here precisely because its frac is 0:
    _resolve_scaled_params only overwrites the literal when the frac is truthy,
    so unlike [xgb.params] this one survives to the fit.
    """
    assert CONFIG.xgb_noreg.min_child_weight_frac == 0
    assert CONFIG.xgb_noreg.reg_lambda_frac == 0
    assert CONFIG.xgb_noreg.params["reg_lambda"] == 0
    assert CONFIG.xgb_noreg.params.get("early_stopping_rounds") is None
    assert CONFIG.xgb_noreg.params["max_depth"] > CONFIG.xgb.params["max_depth"]


def test_every_slurm_stage_is_present():
    assert set(CONFIG.slurm) == {"prepare", "train", "backtest", "summarize"}
    for stage in CONFIG.slurm.values():
        assert stage.cpus >= 1 and stage.mem and stage.time


def test_missing_file_raises():
    with pytest.raises(SystemExit):
        load(CONFIG_PATH.parent / "does_not_exist.toml")


def test_unknown_key_raises_rather_than_being_ignored(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(CONFIG_PATH.read_text().replace("horizon_days", "horizen_days"))
    with pytest.raises(TypeError):
        load(bad)
