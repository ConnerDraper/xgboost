"""Leakage guard for the backtest harvest.

The backtester pays a portfolio the return on the *same* date as its weights.
Because a position dated t is decided from information through the close of day
t, crediting it with the day-t return is look-ahead. ``evaluation.to_tradeable``
shifts each date forward one trading day so the same-date join in
``generate_returns_from_weights`` actually harvests the next day's return.

These tests pin that behaviour so the one-day slip cannot silently return.
"""

import datetime as dt

import polars as pl

from xgb_alpha.evaluation import to_tradeable

D = [dt.date(2020, 1, d) for d in (2, 3, 6, 7, 8)]  # five consecutive trading days


def _weights(rows: list[tuple[dt.date, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["date", "barrid", "weight"], orient="row")


def _same_date_harvest(weights: pl.DataFrame, returns: pl.DataFrame) -> pl.DataFrame:
    """Mirror of sf_quant's generate_returns_from_weights: join weights to
    returns on the same date and sum weight*return per date."""
    return (
        weights.join(returns, on=["date", "barrid"], how="left")
        .group_by("date")
        .agg(pl.col("weight").mul("return").sum().alias("return"))
        .sort("date")
    )


def test_to_tradeable_shifts_each_date_to_its_successor():
    w = _weights([(D[0], "A", 1.0), (D[1], "A", 2.0), (D[2], "A", 3.0)])
    shifted = to_tradeable(w).sort("date")
    # weights that were dated D0, D1 now sit on D1, D2; D2 (the last) is dropped.
    assert shifted["date"].to_list() == [D[1], D[2]]
    assert shifted["weight"].to_list() == [1.0, 2.0]


def test_earliest_date_disappears_and_one_row_per_name_is_dropped():
    # The next-trading-day map comes from the weight frame's own dates, so the
    # first date never receives anything and each name loses its last-date row.
    w = _weights([(d, "A", 1.0) for d in D])
    shifted = to_tradeable(w)
    assert D[0] not in shifted["date"].to_list()
    assert shifted.height == len(D) - 1


def test_tradeable_harvest_earns_next_day_return():
    # Two names, known returns. A position held from t earns t+1's return.
    returns = pl.DataFrame(
        [
            (D[0], "A", 0.01), (D[0], "B", -0.02),
            (D[1], "A", 0.03), (D[1], "B", 0.04),
            (D[2], "A", -0.05), (D[2], "B", 0.06),
        ],
        schema=["date", "barrid", "return"],
        orient="row",
    )
    # Weights exist on D0 and D1 (a real backtest has weights every day). D0's
    # weights shift to D1 and earn D1's return; D1 is the frame's last date so
    # its weights have no successor and drop out.
    w = _weights(
        [(D[0], "A", 1.0), (D[0], "B", -1.0), (D[1], "A", 0.5), (D[1], "B", 0.5)]
    )
    harvested = _same_date_harvest(to_tradeable(w), returns)
    assert harvested["date"].to_list() == [D[1]]
    assert abs(harvested["return"][0] - (1.0 * 0.03 + -1.0 * 0.04)) < 1e-12


def test_same_day_only_signal_has_no_tradeable_edge():
    """A signal that is perfect same-day but pure noise on t+1 should look
    great under the same-date harvest and worthless under the tradeable one."""
    import random

    random.seed(0)
    rows_ret, rows_w = [], []
    for d in D:
        for b in ("A", "B", "C", "D"):
            r = random.gauss(0, 0.02)
            rows_ret.append((d, b, r))
            rows_w.append((d, b, r))  # weight == same-day return (max look-ahead)
    returns = pl.DataFrame(rows_ret, schema=["date", "barrid", "return"], orient="row")
    weights = _weights(rows_w)

    same_day = _same_date_harvest(weights, returns)["return"]
    tradeable = _same_date_harvest(to_tradeable(weights), returns)["return"]

    # Same-day harvest captures the planted edge: every day is positive (w*r=r^2).
    assert (same_day > 0).all()
    # Tradeable harvest sees an unrelated day, so the mean edge collapses toward 0.
    assert abs(tradeable.mean()) < same_day.mean()


if __name__ == "__main__":  # allow running without pytest installed
    import sys

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
    sys.exit(0)
