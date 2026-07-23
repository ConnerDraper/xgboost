"""Guards on exponential recency weighting.

Two properties matter beyond the decay itself: weights are keyed to the
*date* (so a growing universe does not silently tilt the fit further toward
recent years), and they are normalized to mean 1 (so XGBoost's
min_child_weight, a sum of hessians, keeps its intended meaning).
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from xgb_alpha.features.sample_weights import effective_sample_size, recency_weights

TRAIN_DAYS = 1260  # the 5-year training window the run actually uses


def _dates(n: int) -> pl.Series:
    return pl.Series("date", [dt.date(2015, 1, 1) + dt.timedelta(days=i) for i in range(n)])


def test_none_half_life_is_equal_weighting():
    w = recency_weights(_dates(100), None)
    assert (w == 1.0).all()
    assert effective_sample_size(w) == pytest.approx(100)


def test_weights_are_normalized_to_mean_one():
    for half_life in (126, 252, 504, 1260):
        w = recency_weights(_dates(TRAIN_DAYS), half_life)
        assert w.mean() == pytest.approx(1.0), half_life


def test_effective_sample_size_matches_the_documented_table():
    # These are the numbers config.SampleWeightConfig quotes to justify the
    # default of 504; if they drift, the docstring is lying.
    expected = {252: 0.542, 504: 0.807, 1260: 0.962}
    for half_life, fraction in expected.items():
        w = recency_weights(_dates(TRAIN_DAYS), half_life)
        assert effective_sample_size(w) / TRAIN_DAYS == pytest.approx(
            fraction, abs=0.005
        ), half_life


def test_oldest_to_newest_ratio_is_the_half_life_decay():
    w = recency_weights(_dates(TRAIN_DAYS), 504)
    # 1259 days of age over a 504-day half-life
    assert w.min() / w.max() == pytest.approx(0.5 ** (1259 / 504), rel=1e-9)


def test_all_rows_on_a_date_share_one_weight():
    # Three names on the old date, one on the new: the weight must depend on
    # the date alone, not on how many rows that date happens to carry.
    old, new = dt.date(2020, 1, 2), dt.date(2020, 1, 3)
    dates = pl.Series("date", [old, old, old, new])
    w = recency_weights(dates, 1)
    assert w[0] == w[1] == w[2]
    assert w[3] == pytest.approx(2 * w[0])


def test_row_order_does_not_matter():
    dates = pl.Series("date", [dt.date(2020, 1, d) for d in (5, 2, 4, 2, 3)])
    w = recency_weights(dates, 2)
    by_date = dict(zip(dates.to_list(), w))
    assert by_date[dt.date(2020, 1, 2)] < by_date[dt.date(2020, 1, 5)]
    assert w[1] == w[3]  # the two rows dated Jan 2


def test_shorter_half_life_concentrates_more():
    sizes = [
        effective_sample_size(recency_weights(_dates(TRAIN_DAYS), h))
        for h in (126, 252, 504, 1260, None)
    ]
    assert sizes == sorted(sizes), "ESS must increase with half-life"


def test_rejects_nonpositive_half_life():
    with pytest.raises(ValueError):
        recency_weights(_dates(10), 0)
