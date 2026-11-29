"""Test discovery of processed Parquets used by possession processing."""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.ingest import scan_processed_files
from tempoctrl.gradient_sports.possessions_load import possessions_load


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


@pytest.mark.parametrize(
    "alias_kind", ["same", "relative_absolute", "parent_path", "symlink"]
)
def test_processed_scanner_rejects_repeated_resolved_paths_before_reading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias_kind: str,
) -> None:
    """Reject repeated files before attempting to read Parquet metadata.

    Input selects an empty Parquet twice, using identical paths, mixed
    relative and absolute paths, a parent-directory alias, or a symlink.
    Expect ValueError naming both selections and their resolved target,
    rather than an unreadable-Parquet error. Catch accidental repeated
    scans or validation limited to identical path strings.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "101.parquet"
    source.touch()
    alias = source
    if alias_kind == "relative_absolute":
        alias = Path("101.parquet")
    elif alias_kind == "parent_path":
        (tmp_path / "nested").mkdir()
        alias = tmp_path / "nested" / ".." / source.name
    elif alias_kind == "symlink":
        alias = tmp_path / "alias.parquet"
        alias.symlink_to(source)

    with pytest.raises(
        ValueError, match="Duplicate processed Parquet input:"
    ) as error:
        scan_processed_files([source, alias])

    assert str(source) in str(error.value)
    assert str(alias) in str(error.value)
    assert str(source.resolve()) in str(error.value)


def test_processed_scanner_rejects_symlink_aliases_in_directory_discovery(
    tmp_path: Path,
) -> None:
    """Reject a directory containing two paths to one Parquet file.

    Input contains an empty 101.parquet and alias.parquet pointing to
    it. Expect a duplicate-path error before any metadata read, catching
    validation applied only to explicitly supplied file sequences.
    """
    source = tmp_path / "101.parquet"
    source.touch()
    alias = tmp_path / "alias.parquet"
    alias.symlink_to(source)

    with pytest.raises(
        ValueError, match="Duplicate processed Parquet input:"
    ) as error:
        scan_processed_files(tmp_path)

    assert str(source) in str(error.value)
    assert str(alias) in str(error.value)


@pytest.mark.parametrize("columns", [None, ("game_id", "x")])
def test_processed_scanner_preserves_distinct_files_and_repeated_rows(
    tmp_path: Path,
    columns: tuple[str, ...] | None,
) -> None:
    """Preserve distinct files even when names and row contents match.

    Input has two separate 101.parquet files in different directories,
    each containing the same two rows with Int32 IDs and a null x value.
    Expect four rows with unchanged dtypes and requested columns from a
    lazy query. Catch rejecting basenames or dropping equal source rows
    instead of rejecting repeated resolved paths.
    """
    source = pl.DataFrame({
        "game_id": pl.Series([101, 101], dtype=pl.Int32),
        "framenum": [1, 2],
        "x": [1.5, None],
    })
    paths = []
    for directory_name in ("first", "second"):
        directory = tmp_path / directory_name
        directory.mkdir()
        path = directory / "101.parquet"
        source.write_parquet(path)
        paths.append(path)

    result = scan_processed_files(paths, columns=columns)

    expected = pl.concat([source, source])
    if columns is not None:
        expected = expected.select(columns)
    assert isinstance(result, pl.LazyFrame)
    assert_frame_equal(result.collect(), expected)


def test_possessions_loader_rejects_repeated_inputs_without_output(
    tmp_path: Path,
) -> None:
    """Protect direct possession loading from scanning one file twice.

    Input is one empty match file selected twice through the real
    loader, bypassing pipeline FPS resolution. Expect a duplicate-path
    error before transformations or output creation. Catch repeated
    inputs reaching possession calculations through the direct API.
    """
    source = tmp_path / "101.parquet"
    source.touch()
    output_dir = tmp_path / "analysis"

    with pytest.raises(ValueError, match="Duplicate processed Parquet input"):
        possessions_load(
            [source, source], "frames.parquet", output_dir=output_dir,
            frame_rate=25.0,
        )

    assert not output_dir.exists()
