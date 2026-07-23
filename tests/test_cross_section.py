"""Guards on the winsorized cross-sectional z-score.

The subtle failure this pins: re-standardizing *after* clipping can undo the
clip. If the pre-clip pass uses mean/std, a single extreme value inflates the
std enough that its own score lands inside the clip bound; the clip then does
nothing, and the second standardization hands the outlier back at z ~ 50.
Using median/MAD for the clipping pass is what prevents that, and
test_extreme_outlier_is_actually_clipped is the test that catches a regression.
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from xgb_alpha.features.cross_section import zscore

D = [dt.date(2020, 1, d) for d in (2, 3, 6)]


def _frame(values_by_date: dict[dt.date, list[float | None]]) -> pl.DataFrame:
    rows = [
        (date, f"{date}_{i}", v)
        for date, values in values_by_date.items()
        for i, v in enumerate(values)
    ]
    return pl.DataFrame(rows, schema=["date", "barrid", "x"], orient="row")


def test_standardizes_within_each_date_independently():
    df = _frame({D[0]: [1.0, 2, 3, 4, 5], D[1]: [100.0, 200, 300, 400, 500]})
    out = zscore(df, ["x"])
    stats = out.group_by("date").agg(
        pl.col("x").mean().alias("m"), pl.col("x").std().alias("s")
    )
    assert np.allclose(stats["m"].to_list(), 0, atol=1e-12)
    assert np.allclose(stats["s"].to_list(), 1, atol=1e-12)


def test_extreme_outlier_is_actually_clipped():
    # 3000 fat-tailed names plus one 1e6 value. With a mean/std pre-clip pass
    # the outlier would survive at z ~ 55; with median/MAD it must land inside
    # a small multiple of the clip bound.
    rng = np.random.default_rng(0)
    values = rng.standard_t(3, 3000)
    values[0] = 1e6
    out = zscore(_frame({D[0]: list(values)}), ["x"]).get_column("x").to_numpy()
    assert out.max() < 4.0, f"outlier survived winsorization at z={out.max():.1f}"
    assert int(out.argmax()) == 0, "clipping must preserve rank order"


def test_clean_data_passes_through_nearly_unchanged():
    rng = np.random.default_rng(1)
    values = rng.standard_normal(3000)
    out = zscore(_frame({D[0]: list(values)}), ["x"]).get_column("x").to_numpy()
    assert np.corrcoef(out, values)[0, 1] > 0.999


def test_degenerate_cross_sections_do_not_produce_nan_or_inf():
    # single name, constant cross-section, all-null date
    df = _frame({D[0]: [7.0], D[1]: [5.0, 5.0, 5.0], D[2]: [None, None]})
    out = zscore(df, ["x"]).get_column("x").to_numpy()
    assert np.isfinite(out).all()
    assert (out == 0).all()


def test_nulls_are_excluded_from_moments_then_filled_with_zero():
    # The nulls must not pull the mean; the three real values carry it, and the
    # filled zeros land at the (post-standardization) mean rather than reading
    # as extreme observations.
    df = _frame({D[0]: [1.0, 2.0, 3.0, None, None]})
    out = zscore(df, ["x"]).get_column("x").to_list()
    assert out[3] == 0.0 and out[4] == 0.0
    assert out[0] < 0 < out[2]
    assert abs(out[1]) < 1e-12  # the median value maps to 0


def test_mad_zero_falls_back_to_std():
    # >50% ties make the MAD 0; without the fallback this divides by zero.
    df = _frame({D[0]: [1.0] * 7 + [9.0, 10.0, 11.0]})
    out = zscore(df, ["x"]).get_column("x").to_numpy()
    assert np.isfinite(out).all()
    assert out[0] < out[7] < out[8] < out[9]


def test_a_single_nan_does_not_wipe_out_its_whole_date():
    """polars' median/mean/std skip nulls but *propagate* NaN.

    Before the NaN->null sanitize at the top of zscore, one NaN anywhere in a
    date's cross-section turned that date's moments NaN, so every name on that
    date was filled to 0 and the signal silently vanished. A 0/0 in the Amihud
    illiquidity signal did exactly this to 97% of the panel.
    """
    df = _frame({D[0]: [1.0, float("nan"), 3.0, 4.0, 5.0], D[1]: [1.0, 2, 3, 4, 5]})
    out = zscore(df, ["x"])
    contaminated = out.filter(pl.col("date") == D[0]).get_column("x").to_numpy()
    assert np.isfinite(contaminated).all()
    # The four real values must still be spread out, not all collapsed to 0.
    assert contaminated.std() > 0.5
    assert contaminated[1] == 0.0  # the NaN itself reads as missing
    assert contaminated[0] < contaminated[2] < contaminated[3] < contaminated[4]
    # The clean date is untouched. ddof=1 to match polars' sample std.
    clean = out.filter(pl.col("date") == D[1]).get_column("x").to_numpy()
    assert clean.std(ddof=1) == pytest.approx(1.0)


def test_sign_flip_commutes_with_zscoring():
    # compute_signals applies direction *before* this runs; that is only exact
    # if negating the input negates the output.
    values = [1.0, 5.0, 2.0, 9.0, -3.0]
    positive = zscore(_frame({D[0]: values}), ["x"]).get_column("x").to_numpy()
    negative = zscore(
        _frame({D[0]: [-v for v in values]}), ["x"]
    ).get_column("x").to_numpy()
    assert np.allclose(positive, -negative, atol=1e-12)
