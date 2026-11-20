"""Test discovery of processed Parquets used by possession processing."""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.ingest import scan_processed_files


@pytest.mark.parametrize("use_string_path", [False, True])
def test_processed_scanner_ignores_parquet_named_directories(
    tmp_path: Path,
    use_string_path: bool,
) -> None:
    """Scan immediate files and ignore directories matching the pattern.

    Input is a two-row Parquet with Int32 game IDs and a nullable x
    coordinate, plus 102.parquet and backup.parquet directories holding
    nested files. Expect exactly the source rows, nulls, and schema from
    a lazy scan. Catch directory reads or recursive row inclusion after
    FPS discovery has already filtered out those directories.
    """
    expected = pl.DataFrame({
        "game_id": pl.Series([101, 101], dtype=pl.Int32),
        "framenum": [1, 2],
        "x": [1.5, None],
    })
    expected.write_parquet(tmp_path / "101.parquet")
    for name in ("102.parquet", "backup.parquet"):
        nested = tmp_path / name
        nested.mkdir()
        pl.DataFrame({"other": [999]}).write_parquet(nested / "103.parquet")
    selection = str(tmp_path) if use_string_path else tmp_path

    result = scan_processed_files(selection)

    assert isinstance(result, pl.LazyFrame)
    assert_frame_equal(result.collect(), expected)


def test_processed_scanner_requires_regular_parquet_files(
    tmp_path: Path,
) -> None:
    """Reject an input directory containing only Parquet directories.

    Input has 101.parquet and backup.parquet directories, but no regular
    Parquet files. Expect FileNotFoundError naming the input directory,
    catching an invalid scan or misleading success with no real input.
    """
    (tmp_path / "101.parquet").mkdir()
    (tmp_path / "backup.parquet").mkdir()

    with pytest.raises(
        FileNotFoundError, match="No integrated Parquet files found in:"
    ) as error:
        scan_processed_files(tmp_path)

    assert str(tmp_path) in str(error.value)
