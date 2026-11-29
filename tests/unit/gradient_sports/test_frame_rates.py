"""Tests for match-level Gradient Sports frame-rate metadata."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest

from pipelines import pipeline_possessions
from tempoctrl.gradient_sports.frame_rates import (
    GRADIENT_SPORTS_DEFAULT_FPS,
    FrameRateSpec,
    GameFrameRate,
    add_frame_rate_column,
    resolve_gradient_sports_frame_rates,
)


def test_resolver_uses_metadata_and_default_by_match(
    tmp_path: Path,
) -> None:
    """Resolve each game's FPS without reading tracking rows.

    Behavior:
        Match integrated parquet filenames to optional metadata JSON and
        use the global default only when a matching JSON is absent.

    Input:
        Empty match files 10516 and 10517, with a 50-fps metadata file
        supplied only for match 10517.

    Expected:
        Sorted resolutions assign the global default to 10516 and the
        metadata rate to 10517, with their sources recorded.

    Guards against:
        Applying one match's FPS globally, requiring every metadata
        file,
        or depending on the contents of large parquet datasets.
    """
    match_dir = tmp_path / "integrated"
    metadata_dir = tmp_path / "metadata"
    match_dir.mkdir()
    metadata_dir.mkdir()
    (match_dir / "10517.parquet").touch()
    (match_dir / "10516.parquet").touch()
    pl.DataFrame({"fps": [50.0]}).write_json(metadata_dir / "10517.json")

    result = resolve_gradient_sports_frame_rates(
        match_dir,
        metadata_dir,
    )

    assert result == (
        GameFrameRate(
            game_id=10516,
            frame_rate=GRADIENT_SPORTS_DEFAULT_FPS,
            source="default",
        ),
        GameFrameRate(
            game_id=10517,
            frame_rate=50.0,
            source="metadata",
        ),
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"other_field": [29.97]},
        {"fps": [0.0]},
        {"fps": [float("nan")]},
    ],
)
def test_resolver_rejects_invalid_existing_metadata(
    tmp_path: Path,
    metadata: dict[str, list[float]],
) -> None:
    """Reject an existing metadata file with unusable FPS data.

    Behavior:
        Treat present metadata as authoritative and validate it rather
        than silently replacing malformed values with the default.

    Input:
        One integrated match and metadata with a missing, zero, or NaN
        FPS value.

    Expected:
        Resolution raises a clear ``ValueError`` mentioning metadata.

    Guards against:
        Hiding corrupt provider metadata behind a plausible default
        rate.
    """
    match_dir = tmp_path / "integrated"
    metadata_dir = tmp_path / "metadata"
    match_dir.mkdir()
    metadata_dir.mkdir()
    (match_dir / "10517.parquet").touch()
    pl.DataFrame(metadata).write_json(metadata_dir / "10517.json")

    with pytest.raises(ValueError, match="Metadata"):
        resolve_gradient_sports_frame_rates(
            match_dir,
            metadata_dir,
        )


@pytest.mark.parametrize("use_string_path", [False, True])
@pytest.mark.parametrize(
    "directory_name", ["102.parquet", "backup.parquet", "0101.parquet"]
)
def test_resolver_ignores_parquet_named_directories(
    tmp_path: Path,
    use_string_path: bool,
    directory_name: str,
) -> None:
    """Resolve FPS only for immediate regular match files.

    Input is one empty 101.parquet file and a Parquet-named directory
    with a numeric, nonnumeric, or alias name containing a nested match.
    Expect only match 101 with fallback FPS. Empty file contents prove
    discovery does not scan rows. Catch phantom or recursive matches.
    """
    match_dir = tmp_path / "integrated"
    match_dir.mkdir()
    (match_dir / "101.parquet").touch()
    nested = match_dir / directory_name
    nested.mkdir()
    (nested / "103.parquet").touch()
    selection = str(match_dir) if use_string_path else match_dir

    result = resolve_gradient_sports_frame_rates(
        selection, tmp_path / "metadata"
    )

    assert result == (
        GameFrameRate(101, GRADIENT_SPORTS_DEFAULT_FPS, "default"),
    )


def test_resolver_requires_regular_files_after_directory_filtering(
    tmp_path: Path,
) -> None:
    """Report missing input when only Parquet-named directories exist.

    Input contains a directory named 101.parquet and no regular match
    file. Expect FileNotFoundError rather than a frame-rate resolution,
    catching an empty discovery result being treated as a valid match.
    """
    (tmp_path / "101.parquet").mkdir()

    with pytest.raises(FileNotFoundError, match="No integrated match"):
        resolve_gradient_sports_frame_rates(tmp_path, tmp_path / "metadata")


@pytest.mark.parametrize("selection_kind", ["directory", "sequence"])
def test_resolver_rejects_duplicate_numeric_ids_before_metadata_reads(
    tmp_path: Path,
    selection_kind: str,
) -> None:
    """Reject alias filenames before reading any match metadata.

    Input files 101.parquet and 0101.parquet both identify match 101;
    its metadata is deliberately invalid JSON. Expect a duplicate-ID
    ValueError naming both paths, not a JSON error. Catch silent ID
    collisions, duplicated matches, or metadata reads before validation.
    """
    match_dir = tmp_path / "integrated"
    match_dir.mkdir()
    paths = [match_dir / name for name in ("101.parquet", "0101.parquet")]
    for path in paths:
        path.touch()
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "101.json").write_text("invalid JSON")
    selection = match_dir if selection_kind == "directory" else paths

    with pytest.raises(
        ValueError, match="Duplicate integrated match ID 101:"
    ) as error:
        resolve_gradient_sports_frame_rates(selection, metadata_dir)

    assert all(str(path) in str(error.value) for path in paths)


@pytest.mark.parametrize("different_directory", [False, True])
def test_resolver_rejects_repeated_paths_and_ids_across_directories(
    tmp_path: Path,
    different_directory: bool,
) -> None:
    """Reject repeated selections even when paths live in other folders.

    Input selects 101.parquet twice or two distinct files named
    101.parquet in separate directories. Expect a duplicate-ID error
    naming both paths. Catch path-only deduplication or double counting
    a match supplied more than once.
    """
    first = tmp_path / "101.parquet"
    first.touch()
    second = first
    if different_directory:
        other = tmp_path / "other"
        other.mkdir()
        second = other / "101.parquet"
        second.touch()

    with pytest.raises(
        ValueError, match="Duplicate integrated match ID 101:"
    ) as error:
        resolve_gradient_sports_frame_rates(
            [first, second], tmp_path / "metadata"
        )

    assert str(first) in str(error.value)
    assert str(second) in str(error.value)


@pytest.mark.parametrize("selection_kind", ["single", "sequence"])
def test_resolver_preserves_unique_alternative_filename_support(
    tmp_path: Path,
    selection_kind: str,
) -> None:
    """Allow a unique numeric filename without imposing canonical names.

    Input is one empty 0101.parquet file and metadata for numeric ID 101
    at 25 FPS. Expect one metadata-derived resolution for 101, catching
    accidental rejection of unique aliases while fixing duplicate IDs.
    """
    path = tmp_path / "0101.parquet"
    path.touch()
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    pl.DataFrame({"fps": [25.0]}).write_json(metadata_dir / "101.json")
    selection = path if selection_kind == "single" else [path]

    assert resolve_gradient_sports_frame_rates(selection, metadata_dir) == (
        GameFrameRate(101, 25.0, "metadata"),
    )


def test_pipeline_rejects_repeated_matches_before_loading_possessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop repeated inputs before building or writing possession data.

    Input selects one empty 101.parquet twice; the real FPS resolver
    runs while the possession loader is mocked. Expect a duplicate-ID
    error and no loader call or output directory. Catch a pipeline that
    passes repeated tracking rows into transforms and tempo summaries.
    """
    path = tmp_path / "101.parquet"
    path.touch()
    loader = Mock()
    monkeypatch.setattr(pipeline_possessions, "possessions_load", loader)
    output_dir = tmp_path / "analysis"

    with pytest.raises(ValueError, match="Duplicate integrated match ID"):
        pipeline_possessions.run_pipeline(
            [path, path], metadata_dir=tmp_path / "metadata",
            output_dir=output_dir,
        )

    loader.assert_not_called()
    assert not output_dir.exists()


@pytest.mark.parametrize("tolerance", [None, 0.01, 0.05, 0.10, 1.0])
def test_pipeline_forwards_ball_reconciliation_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tolerance: float | None,
) -> None:
    """Forward sensitivity settings from the pipeline to its loader.

    One empty match file and local 25 FPS metadata exercise the real
    resolver; the mocked loader returns one output path. Expect the
    selected tolerance and match FPS unchanged in its arguments, catching
    a pipeline that silently substitutes the one metre primary setting.
    """
    input_path = tmp_path / "101.parquet"
    input_path.touch()
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    pl.DataFrame({"fps": [25.0]}).write_json(metadata_dir / "101.json")
    loader = Mock(return_value=(tmp_path / "frames.parquet",))
    monkeypatch.setattr(pipeline_possessions, "possessions_load", loader)

    pipeline_possessions.run_pipeline(
        input_path, metadata_dir=metadata_dir,
        output_dir=tmp_path / "output",
        ball_reconciliation_tolerance_m=tolerance,
    )

    assert loader.call_args.kwargs["ball_reconciliation_tolerance_m"] == (
        tolerance
    )
    assert loader.call_args.kwargs["frame_rate"] == {101: 25.0}


@pytest.mark.parametrize(
    "frame_rate",
    [True, False, {101: True}, {101: False}, {101: 25.0, 102: True}],
)
def test_frame_rate_column_rejects_boolean_scalars_and_mapping_values(
    frame_rate: FrameRateSpec,
) -> None:
    """Reject Boolean FPS values before building movement metrics.

    Input contains two game IDs and either a Boolean scalar or a
    mapping with a Boolean value, optionally mixed with a valid rate.
    Expect ValueError mentioning Boolean values before collection.
    Catch True silently becoming 1 FPS or being accepted inside a map.
    """
    source = pl.DataFrame({"game_id": [101, 102]}).lazy()

    with pytest.raises(ValueError, match="Boolean values are not allowed"):
        add_frame_rate_column(source, frame_rate)


@pytest.mark.parametrize("default_frame_rate", [True, False])
@pytest.mark.parametrize("has_metadata", [False, True])
def test_resolver_rejects_boolean_fallback_even_when_metadata_exists(
    tmp_path: Path,
    default_frame_rate: bool,
    has_metadata: bool,
) -> None:
    """Reject Boolean defaults consistently with metadata validation.

    Input is one empty match file, a Boolean default rate, and optional
    valid 25-FPS metadata. Expect ValueError in both cases, catching an
    invalid fallback being accepted until a later match needs it.
    """
    path = tmp_path / "101.parquet"
    path.touch()
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    if has_metadata:
        pl.DataFrame({"fps": [25.0]}).write_json(metadata_dir / "101.json")

    with pytest.raises(ValueError, match="Boolean values are not allowed"):
        resolve_gradient_sports_frame_rates(
            path, metadata_dir, default_frame_rate=default_frame_rate
        )


@pytest.mark.parametrize(
    ("frame_rate", "expected"),
    [
        (1, [1.0, 1.0]),
        (29.97, [29.97, 29.97]),
        ({101: 1, 102: 50}, [1.0, 50.0]),
        ({101: 25.0, 102: 29.97}, [25.0, 29.97]),
    ],
)
def test_frame_rate_column_preserves_valid_numeric_rates(
    frame_rate: FrameRateSpec,
    expected: list[float],
) -> None:
    """Keep positive integer and float FPS values, including numeric 1.

    Input contains two games with a scalar or per-game numeric rate.
    Expect two unchanged game IDs and explicit Float64 rates. Catch
    rejecting 1 along with True, changing mapping lookup, or changing
    rate dtypes while excluding Boolean inputs.
    """
    source = pl.DataFrame({"game_id": [101, 102]}).lazy()

    result = add_frame_rate_column(source, frame_rate).collect()

    assert result["game_id"].to_list() == [101, 102]
    assert result["frame_rate"].to_list() == expected
    assert result.schema["frame_rate"] == pl.Float64


def test_pipeline_defaults_to_one_metre_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward one metre when the pipeline receives no tolerance override.

    One empty match file and 25 FPS metadata exercise resolution with
    a mocked loader. Expect the literal 1.0 m tolerance and match FPS
    in its arguments. Catch a pipeline signature retaining the former
    default while explicit sensitivity overrides continue to work.
    """
    input_path = tmp_path / "101.parquet"
    input_path.touch()
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    pl.DataFrame({"fps": [25.0]}).write_json(metadata_dir / "101.json")
    loader = Mock(return_value=(tmp_path / "frames.parquet",))
    monkeypatch.setattr(pipeline_possessions, "possessions_load", loader)
    pipeline_possessions.run_pipeline(
        input_path, metadata_dir=metadata_dir,
        output_dir=tmp_path / "output",
    )
    assert loader.call_args.kwargs["ball_reconciliation_tolerance_m"] == 1.0
    assert loader.call_args.kwargs["frame_rate"] == {101: 25.0}
