"""Boundary module: performance metrics and the run's two report artifacts.

Every model produces one row of summary.csv and one line on comparison.png.
Nothing else is written — no per-model tables, charts or folders.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # compute nodes are headless

import matplotlib.pyplot as plt
import polars as pl
import sf_quant.performance as sfp

# Categorical slots 1-5 of the validated default palette, in fixed order —
# assigned to models by registry position, never by rank, so adding a model
# never repaints the others. Validated for the light surface #fcfcfb: worst
# adjacent CVD dE 9.1 (protan), worst adjacent normal-vision dE 19.6. Aqua,
# yellow and magenta fall below 3:1 contrast, which obliges the relief rule —
# hence the direct end-of-line labels in plot_comparison, and summary.csv as a
# table view.
_SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_MUTED = "#52514e"
_GRID = "#dddddd"


# ── Return harvesting (leakage-safe) ─────────────────────────────────────────

def to_tradeable(weights: pl.DataFrame) -> pl.DataFrame:
    """Relabel each day's weights to the *next* trading date in the frame.

    ``sfp.generate_returns_from_weights`` joins weights to returns on the same
    date, so it credits the portfolio built from ``alpha_t`` with ``return_t`` —
    the day-t return, which overlaps the trailing returns the signals are built
    from (and the very window the model forecasts). That is look-ahead. A
    position decided from information through the close of day t can only earn
    day t+1's return, so we shift each date forward one trading day before
    harvesting. The final date has no successor and is dropped.

    Turnover is intentionally *not* run through this — it is a property of the
    consecutive decision dates, and a uniform relabel leaves it unchanged.
    """
    next_date = (
        weights.select("date")
        .unique()
        .sort("date")
        .with_columns(next_date=pl.col("date").shift(-1))
    )
    return (
        weights.join(next_date, on="date", how="left")
        .drop_nulls("next_date")
        .drop("date")
        .rename({"next_date": "date"})
    )


def harvest_returns(weights: pl.DataFrame) -> pl.DataFrame:
    """Leakage-safe daily portfolio returns: next-day return of each position."""
    return sfp.generate_returns_from_weights(
        to_tradeable(weights.select("date", "barrid", "weight"))
    )


def multi_returns(named_weights: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Stack per-model daily returns into (date, portfolio, return)."""
    return pl.concat(
        harvest_returns(weights)
        .with_columns(pl.lit(name).alias("portfolio"))
        .select("date", "portfolio", "return")
        for name, weights in named_weights.items()
    )


def alpha_ics(
    alphas: pl.DataFrame, security_returns: pl.DataFrame, horizon_days: int
) -> pl.DataFrame:
    """Daily rank ICs of alphas against the *strictly forward* return over the
    model's horizon. security_returns is (date, barrid, return).

    Alphas are shifted one trading day forward first, so the return window runs
    t+1..t+horizon and never includes the day-t return the signals are built
    from — the same leakage guard the backtest harvest uses."""
    return sfp.generate_alpha_ics(
        to_tradeable(alphas.select("date", "barrid", "alpha")),
        security_returns.select("date", "barrid", "return").drop_nulls(),
        method="rank",
        window=horizon_days,
    )


# ── The one table ────────────────────────────────────────────────────────────

def _max_drawdown(returns: pl.DataFrame) -> float:
    drawdown = sfp.generate_drawdown_from_returns(returns)
    return sfp.generate_drawdown_summary_table(drawdown)["Max Drawdown (%)"][0]


def _ic_stats(ics: pl.DataFrame) -> tuple[float | None, float | None]:
    mean = ics.get_column("ic").mean()
    std = ics.get_column("ic").std()
    if mean is None or not std:
        return mean, None
    return mean, mean / std * (252**0.5)


def build_summary(
    named_weights: dict[str, pl.DataFrame],
    named_alphas: dict[str, pl.DataFrame],
    security_returns: pl.DataFrame,
    horizon_days: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One row per model. Returns (summary table, stacked daily returns).

    Return statistics come from sf_quant rather than being recomputed here, so
    they agree with the rest of the fund's tooling; the join back onto the
    lowercase model name undoes ``generate_multi_returns_summary_table``'s
    title-casing.

    ``Realized Active Risk`` is the point of the whole comparison: the backtest
    calibrates gamma per date to a common tracking error, and this column is the
    evidence that it landed there for every model. If one drifts, its Sharpe is
    not comparable to the others and the chart is misleading.
    """
    returns = multi_returns(named_weights)
    base = sfp.generate_multi_returns_summary_table(returns).with_columns(
        pl.col("Portfolio").str.to_lowercase().alias("Model")
    )

    rows = []
    for name, weights in named_weights.items():
        model_returns = returns.filter(pl.col("portfolio") == name)
        mean_ic, ic_ir = (
            _ic_stats(alpha_ics(named_alphas[name], security_returns, horizon_days))
            if name in named_alphas
            else (None, None)
        )
        rows.append(
            {
                "Model": name,
                "Max Drawdown (%)": _max_drawdown(model_returns),
                "Mean Turnover": sfp.get_turnover_stats(
                    weights.select("date", "barrid", "weight")
                )["Mean Turnover"][0],
                "Mean Fwd Rank IC": mean_ic,
                "IC IR": ic_ir,
                "Realized Active Risk": (
                    weights.get_column("active_risk").mean()
                    if "active_risk" in weights.columns
                    else None
                ),
            }
        )

    summary = (
        base.join(pl.DataFrame(rows), on="Model", how="left")
        .select(
            "Model",
            "Count",
            "Mean Return (%)",
            "Volatility (%)",
            "Total Return (%)",
            "Sharpe",
            "Max Drawdown (%)",
            "Mean Turnover",
            "Mean Fwd Rank IC",
            "IC IR",
            "Realized Active Risk",
        )
        .with_columns(
            pl.col("Mean Fwd Rank IC", "IC IR", "Realized Active Risk").round(4)
        )
        .sort("Sharpe", descending=True, nulls_last=True)
    )
    return summary, returns


# ── The one chart ────────────────────────────────────────────────────────────

def _place_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge overlapping end-of-line labels apart, preserving their order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for position, index in enumerate(order):
        if position == 0:
            continue
        previous = placed[order[position - 1]]
        placed[index] = max(placed[index], previous + min_gap)
    return placed


def plot_comparison(
    returns: pl.DataFrame, path: Path, model_order: list[str]
) -> None:
    """Cumulative *log* returns of every model on one axis.

    Log rather than arithmetic compounding, so a given percentage move covers
    the same vertical distance wherever it lands on the curve. That is what
    keeps several models comparable by eye once they have drifted to different
    levels: under arithmetic compounding the leader's later moves are visually
    magnified purely because it is already ahead.

    This is a presentation choice and it stops here. Every statistic in
    summary.csv — Sharpe, volatility, total return, drawdown, turnover — is
    computed by ``build_summary`` from the simple returns in ``returns``, which
    this function only reads. Nothing downstream sees the log transform.

    Written here rather than via ``sfp.generate_multi_returns_chart`` so the
    model names keep their case and the palette is the validated categorical
    one. Colors are assigned by registry position, so a model's hue never
    changes when the set of models does.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=_SURFACE)
    ax.set_facecolor(_SURFACE)

    ends: dict[str, tuple] = {}
    for index, name in enumerate(model_order):
        series = (
            returns.filter(pl.col("portfolio") == name)
            .sort("date")
            .with_columns(
                pl.col("return").add(1).log().cum_sum().mul(100).alias("cumulative")
            )
        )
        if series.is_empty():
            continue
        color = _SERIES[index % len(_SERIES)]
        dates = series.get_column("date").to_list()
        cumulative = series.get_column("cumulative").to_list()
        ax.plot(dates, cumulative, linewidth=2, color=color, label=name)
        ends[name] = (dates[-1], cumulative[-1], color)

    # Direct end-of-line labels: the relief the palette's contrast WARN
    # obliges, and identity that does not rely on color alone.
    if ends:
        span = max(v[1] for v in ends.values()) - min(v[1] for v in ends.values())
        names = list(ends)
        placed = _place_labels(
            [ends[n][1] for n in names], min_gap=max(span, 1.0) * 0.05
        )
        for name, y in zip(names, placed):
            x, _, color = ends[name]
            ax.annotate(
                f" {name}",
                xy=(x, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=color,
                annotation_clip=False,
            )

    ax.axhline(0, color=_GRID, linewidth=1)
    ax.set_title(
        "Cumulative active log returns, out-of-sample",
        color=_INK,
        fontsize=13,
        loc="left",
        pad=12,
    )
    ax.set_ylabel("Cumulative log return (%)", color=_INK_MUTED, fontsize=10)
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(colors=_INK_MUTED, labelsize=9)
    ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=_INK_MUTED,
        loc="upper left",
        ncols=len(ends) or 1,
    )
    # Room on the right for the direct labels.
    fig.subplots_adjust(right=0.86)
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)
