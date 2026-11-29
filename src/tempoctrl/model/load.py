"""Load model inputs and fitted results."""

from pathlib import Path

import polars as pl

from tempoctrl.model.transform import (
    UPPER_SEGMENT_SPEED_MPS,
    UPPER_TEMPO_MPS,
    filter_model_data,
    filter_possessions_by_segment_speed,
    transform_model_data,
)

FRAME_DATA_PATH = Path("data/analysis/possessions.parquet")


def read_model_data(path: str | Path) -> pl.LazyFrame | pl.DataFrame:
    """Read model data from a supported path."""
    return pl.read_parquet(path, low_memory=True)


def load_curated_model_df(
    path: str | Path,
    *,
    frame_path: str | Path = FRAME_DATA_PATH,
    upper_tempo_mps: float | None = UPPER_TEMPO_MPS,
    upper_segment_speed_mps: float | None = UPPER_SEGMENT_SPEED_MPS,
) -> pl.DataFrame:
    """Screen whole possessions, then curate and standardize model inputs.

    Retain BST below 40 m/s and reject any possession containing a
    finite segment at or above 200 m/s by default. None disables the
    corresponding bound for explicit sensitivity or historical runs.
    Filtering precedes sequence standardization. Preserve source files.
    """
    model_df = filter_model_data(
        read_model_data(path).lazy(), upper_tempo_mps=upper_tempo_mps,
    )
    if upper_segment_speed_mps is not None:
        model_df = filter_possessions_by_segment_speed(
            model_df, pl.scan_parquet(frame_path),
            upper_segment_speed_mps=upper_segment_speed_mps,
        )
    return transform_model_data(
        model_df.collect(), upper_tempo_mps=upper_tempo_mps,
    )
