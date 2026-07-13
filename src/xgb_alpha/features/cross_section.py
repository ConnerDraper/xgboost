"""Cross-sectional normalization. Pure polars, no I/O."""

import polars as pl


def zscore(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Z-score each column across assets within each date."""
    return df.with_columns(
        (pl.col(c) - pl.col(c).mean().over("date")) / pl.col(c).std().over("date")
        for c in columns
    )
