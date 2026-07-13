"""Boundary module: performance metrics and charts via sf_quant.performance.

Also home to the repo's only custom matplotlib (feature importance, alpha
correlation). Chart color roles: sequential blue for magnitude, blue/red
diverging with a neutral midpoint for correlation polarity.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # compute nodes are headless

import matplotlib.pyplot as plt
import polars as pl
import sf_quant.performance as sfp
from matplotlib.colors import LinearSegmentedColormap

_SEQ_BLUE = "#3987e5"
_DIVERGING = LinearSegmentedColormap.from_list(
    "blue_neutral_red", ["#1c5cab", "#f0efec", "#ab3a38"]
)
_INK = "#333333"
_GRID = "#dddddd"


# ── Tables ──────────────────────────────────────────────────────────────────

def summarize(weights: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Sharpe/summary, drawdown, and turnover tables from backtest weights."""
    returns = sfp.generate_returns_from_weights(weights)
    return {
        "returns_summary": sfp.generate_returns_summary_table(returns),
        "drawdown_summary": sfp.generate_drawdown_summary_table(
            sfp.generate_drawdown_from_returns(returns)
        ),
        "turnover": sfp.get_turnover_stats(weights),
    }


def print_summary(name: str, tables: dict[str, pl.DataFrame]) -> None:
    for table_name, table in tables.items():
        print(f"\n=== {name}: {table_name} ===")
        print(table)


# ── Per-experiment charts ───────────────────────────────────────────────────

def make_charts(weights: pl.DataFrame, out_dir: Path, name: str) -> None:
    """Cumulative-returns and drawdown charts from backtest weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    returns = sfp.generate_returns_from_weights(weights)
    sfp.generate_returns_chart(
        returns,
        title=f"{name} — cumulative returns",
        file_name=str(out_dir / "cumulative_returns.png"),
    )
    plt.close("all")
    drawdown = sfp.generate_drawdown_from_returns(returns)
    sfp.generate_drawdown_chart(
        drawdown,
        title=f"{name} — drawdown",
        file_name=str(out_dir / "drawdown.png"),
    )
    plt.close("all")


def alpha_ics(
    alphas: pl.DataFrame, security_returns: pl.DataFrame, horizon_days: int
) -> pl.DataFrame:
    """Daily rank ICs of alphas against realized returns over the model's
    forecast horizon. security_returns is (date, barrid, return)."""
    return sfp.generate_alpha_ics(
        alphas.select("date", "barrid", "alpha"),
        security_returns.select("date", "barrid", "return").drop_nulls(),
        method="rank",
        window=horizon_days,
    )


def make_ic_chart(ics: pl.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sfp.generate_ic_chart(
        ics,
        title=f"{name} — cumulative rank IC",
        ic_type="rank",
        file_name=str(out_dir / "cumulative_ic.png"),
    )
    plt.close("all")


def ic_summary(named_ics: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Mean IC and annualized IC information ratio per experiment."""
    return pl.concat(
        ics.select(
            pl.lit(name).alias("experiment"),
            pl.col("ic").mean().alias("mean_ic"),
            (pl.col("ic").mean() / pl.col("ic").std() * (252**0.5)).alias("ic_ir"),
        )
        for name, ics in named_ics.items()
    )


# ── Cross-experiment comparison ─────────────────────────────────────────────

def multi_returns(named_weights: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Stack per-experiment daily returns into (date, portfolio, return)."""
    return pl.concat(
        sfp.generate_returns_from_weights(weights)
        .with_columns(pl.lit(name).alias("portfolio"))
        .select("date", "portfolio", "return")
        for name, weights in named_weights.items()
    )


def make_comparison(returns: pl.DataFrame, out_dir: Path) -> pl.DataFrame:
    """Combined cumulative-returns chart + summary table across experiments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sfp.generate_multi_returns_chart(
        returns,
        title="Experiment comparison — cumulative returns",
        file_name=str(out_dir / "cumulative_returns.png"),
    )
    plt.close("all")
    return sfp.generate_multi_returns_summary_table(returns)


def alpha_rank_correlation(named_alphas: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Mean per-date cross-sectional rank correlation between each pair of
    experiments' alphas. High off-diagonal values mean the models are making
    the same bets."""
    names = list(named_alphas)
    joined = None
    for name, alphas in named_alphas.items():
        frame = alphas.select("date", "barrid", pl.col("alpha").alias(name))
        joined = frame if joined is None else joined.join(
            frame, on=["date", "barrid"], how="inner"
        )
    ranked = joined.with_columns(pl.col(n).rank().over("date") for n in names)
    rows = []
    for a in names:
        row = {"experiment": a}
        for b in names:
            row[b] = (
                ranked.group_by("date")
                .agg(pl.corr(a, b).alias("corr"))
                .get_column("corr")
                .mean()
            )
        rows.append(row)
    return pl.DataFrame(rows)


# ── Custom plots ────────────────────────────────────────────────────────────

def _recessive_axes(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_INK, labelsize=9)


def plot_feature_importance(
    importance: pl.DataFrame, out_dir: Path, name: str, top_n: int = 20
) -> None:
    """Horizontal bar chart of mean gain per feature (magnitude -> one
    sequential hue, largest at top, recessive grid)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    top = importance.sort("gain", descending=True).head(top_n).sort("gain")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * top.height + 1)))
    ax.barh(top.get_column("feature").to_list(), top.get_column("gain").to_list(),
            color=_SEQ_BLUE, height=0.6)
    ax.set_title(f"{name} — XGBoost feature importance (mean gain)",
                 color=_INK, fontsize=11)
    ax.set_xlabel("gain", color=_INK, fontsize=9)
    ax.grid(axis="x", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _recessive_axes(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def plot_alpha_correlation(matrix: pl.DataFrame, out_dir: Path) -> None:
    """Heatmap of pairwise alpha rank correlations (polarity -> diverging
    blue/neutral/red centered at 0, values labeled in every cell)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = matrix.get_column("experiment").to_list()
    values = matrix.select(names).to_numpy()
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 1.4 * len(names) + 1.5))
    im = ax.imshow(values, cmap=_DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right",
                  color=_INK, fontsize=9)
    ax.set_yticks(range(len(names)), names, color=_INK, fontsize=9)
    for i in range(len(names)):
        for j in range(len(names)):
            ink = "#ffffff" if abs(values[i, j]) > 0.6 else _INK
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    color=ink, fontsize=9)
    ax.set_title("Mean per-date alpha rank correlation", color=_INK, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "alpha_correlation.png", dpi=150)
    plt.close(fig)
