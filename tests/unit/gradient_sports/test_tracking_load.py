"""Test safe publication of lazy processed tracking data."""

from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.tracking_load import load_tracking


@pytest.fixture
def tracking_frame() -> pl.DataFrame:
    """Provide typed tracking rows with nested data and missing IDs.

    Input is synthetic match-101 data with unsorted frames 20 and 10,
    one null event ID, and a null coordinate list. Expect two rows with
    Int32 IDs and List/Struct coordinates, catching data loss, sorting,
    or flattening during output publication.
    """
    return pl.DataFrame(
        {
            "game_id": pl.Series([101, 101], dtype=pl.Int32),
            "framenum": [20, 10],
            "game_event_id": pl.Series([None, 11], dtype=pl.Int32),
            "balls_smooth": [[{"x": 1.0, "y": 2.0}], None],
        }
    )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_tracking_writer_preserves_overwrite_and_data_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracking_frame: pl.DataFrame,
    existing: bool,
    overwrite: bool,
) -> None:
    """Reuse or replace outputs according to the existing overwrite API.

    Input is two typed lazy tracking rows and an optional old file with
    frame 99. Expect old bytes when existing and overwrite=False;
    otherwise publish exact source rows, values, schema, and order at
    the standard path. No temporary files remain. This catches changes
    to defaults, skipping missing outputs, and altered tracking data.
    """
    monkeypatch.chdir(tmp_path)
    target = Path("data/processed/gradient_sports/tracking/101.parquet")
    old_bytes = None
    if existing:
        target.parent.mkdir(parents=True)
        pl.DataFrame({"framenum": [99]}).write_parquet(target)
        old_bytes = target.read_bytes()

    assert load_tracking(tracking_frame.lazy(), 101, overwrite) == target

    if existing and not overwrite:
        assert target.read_bytes() == old_bytes
    else:
        assert_frame_equal(pl.read_parquet(target), tracking_frame)
    assert list(target.parent.iterdir()) == [target]


def test_tracking_writer_keeps_empty_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracking_frame: pl.DataFrame,
) -> None:
    """Write zero rows without inventing data or changing output types.

    Input is the typed empty tracking frame. Expect an empty Parquet
    with the exact original nested schema, catching empty-output errors
    introduced by validation or atomic replacement.
    """
    monkeypatch.chdir(tmp_path)
    empty = tracking_frame.head(0)

    path = load_tracking(empty.lazy(), 101)

    assert_frame_equal(pl.read_parquet(path), empty)
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "failure", ["write", "truncated", "schema", "replace"]
)
def test_tracking_writer_failures_preserve_outputs_and_allow_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracking_frame: pl.DataFrame,
    existing: bool,
    failure: str,
) -> None:
    """Preserve old files until pending output passes validation.

    Input is two valid tracking rows, optionally replacing an old file.
    Inject partial bytes and a write error, unreadable pending bytes,
    valid Parquet with a missing column, or a replacement failure.
    Expect an error and exact old bytes, or no new output if absent.
    Remove temporary files and allow an ordinary retry to publish the
    full source frame. This catches destructive writes, invalid schema
    publication, missing cleanup, and corrupt files blocking retries.
    """
    monkeypatch.chdir(tmp_path)
    target = Path("data/processed/gradient_sports/tracking/101.parquet")
    old_bytes = None
    if existing:
        target.parent.mkdir(parents=True)
        pl.DataFrame({"framenum": [99]}).write_parquet(target)
        old_bytes = target.read_bytes()
    original_sink = pl.LazyFrame.sink_parquet
    original_replace = Path.replace
    written_paths: list[Path] = []

    def failed_sink(
        frame: pl.LazyFrame,
        path: str | Path,
        **kwargs: object,
    ) -> None:
        """Simulate serialization failures or a wrong pending schema.

        Input is a lazy frame and path. Record the destination and emit
        partial bytes, omit a source column, or write normally. Expected
        errors expose direct overwrites and missing output validation.
        """
        path = Path(path)
        written_paths.append(path)
        if failure in ("write", "truncated"):
            path.write_bytes(b"partial processed tracking")
            if failure == "write":
                raise OSError("simulated write failure")
            return
        if failure == "schema":
            frame = frame.drop("balls_smooth")
        original_sink(frame, path, **kwargs)

    def failed_replace(source: Path, destination: str | Path) -> Path:
        """Fail publication only after successful pending validation.

        Input is a temporary file and destination. Raise OSError in
        replacement mode; otherwise replace normally. This catches loss
        of old files between validation and final publication.
        """
        if failure == "replace":
            raise OSError("simulated replacement failure")
        return original_replace(source, destination)

    with (
        patch.object(pl.LazyFrame, "sink_parquet", failed_sink),
        patch.object(Path, "replace", failed_replace),
    ):
        with pytest.raises((OSError, ValueError, pl.exceptions.PolarsError)):
            load_tracking(tracking_frame.lazy(), 101, overwrite=True)

    assert len(written_paths) == 1
    assert written_paths[0] != target
    if existing:
        assert target.read_bytes() == old_bytes
        assert list(target.parent.iterdir()) == [target]
    else:
        assert not target.exists()
        assert list(target.parent.iterdir()) == []
    assert load_tracking(tracking_frame.lazy(), 101, overwrite=True) == target
    assert_frame_equal(pl.read_parquet(target), tracking_frame)
    assert list(target.parent.iterdir()) == [target]
