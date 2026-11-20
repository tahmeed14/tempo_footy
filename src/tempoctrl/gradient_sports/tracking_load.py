"""Load Gradient Sports tracking data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

COLUMN_ORDER = ()


def load_tracking(
    df_in: pl.LazyFrame,
    match_id: int | str,
    overwrite: bool = False,
) -> Path:
    """Publish processed tracking through a validated temporary Parquet.

    Reuse an existing output when overwrite=False; missing files are
    always written. Finish writing and check the temporary file's schema
    before atomically replacing the destination on the same filesystem.
    Handled write, validation, or replacement failures preserve prior
    output and remove temporary files. Preserve rows, order, and dtypes.
    """
    out_path = Path(
        f"data/processed/gradient_sports/tracking/{match_id}.parquet"
    )

    if out_path.exists() and not overwrite:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=out_path.parent, prefix=f".{out_path.stem}-"
    ) as temporary_dir:
        temporary_path = Path(temporary_dir) / out_path.name
        df_in.sink_parquet(temporary_path, compression="zstd")
        written_schema = pl.scan_parquet(temporary_path).collect_schema()
        if written_schema != df_in.collect_schema():
            raise ValueError(f"Processed tracking schema mismatch: {out_path}")
        temporary_path.replace(out_path)
    return out_path
