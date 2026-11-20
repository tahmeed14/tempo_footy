"""Test safe publication of integrated tracking/event data."""

from pathlib import Path
from unittest.mock import Mock, patch

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports import join


@pytest.fixture
def joined_frame() -> pl.DataFrame:
    """Provide typed integrated frames with an unmatched event row.

    Input contains unsorted frames 20 and 10 for match 101, nested ball
    coordinates, and one null player annotation. Expect both rows and
    Int32 IDs, catching sorting, row loss, or nested schema damage.
    """
    return pl.DataFrame(
        {
            "game_id": pl.Series([101, 101], dtype=pl.Int32),
            "framenum": [20, 10],
            "player_id": pl.Series([11, None], dtype=pl.Int64),
            "balls_smooth": [[{"x": 1.0, "y": 2.0}], None],
        }
    )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_integration_loader_preserves_overwrite_and_data_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    joined_frame: pl.DataFrame,
    existing: bool,
    overwrite: bool,
) -> None:
    """Reuse existing files or publish exact lazy join results.

    Input is a mocked two-row join result and an optional old output.
    Expect unchanged bytes and no join call only for existing output
    with overwrite=False; otherwise publish the exact frame. Preserve
    all nulls, nested values, column/row order, and dtypes. This catches
    altered overwrite defaults, dropped unmatched frames, or temp leaks.
    """
    monkeypatch.chdir(tmp_path)
    target = Path("data/integrated/gradient_sports/101.parquet")
    old_bytes = None
    if existing:
        target.parent.mkdir(parents=True)
        pl.DataFrame({"marker": ["old"]}).write_parquet(target)
        old_bytes = target.read_bytes()
    builder = Mock(return_value=joined_frame.lazy())
    monkeypatch.setattr(join, "possession_join", builder)

    assert join.possession_load(101, overwrite) == target

    if existing and not overwrite:
        assert target.read_bytes() == old_bytes
        builder.assert_not_called()
    else:
        assert_frame_equal(pl.read_parquet(target), joined_frame)
        builder.assert_called_once_with(101)
    assert list(target.parent.iterdir()) == [target]


def test_integration_loader_preserves_typed_empty_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    joined_frame: pl.DataFrame,
) -> None:
    """Retain the empty integrated schema without fabricating rows.

    Input is a typed empty lazy join result. Expect an exact empty
    Parquet with nested schema at the normal path, catching empty-file
    validation errors or extra rows introduced by publication.
    """
    monkeypatch.chdir(tmp_path)
    empty = joined_frame.head(0)
    monkeypatch.setattr(join, "possession_join", lambda _: empty.lazy())

    target = join.possession_load(101)

    assert_frame_equal(pl.read_parquet(target), empty)
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "failure", ["write", "truncated", "schema", "replace"]
)
def test_integrated_output_failure_preserves_previous_data_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    joined_frame: pl.DataFrame,
    existing: bool,
    failure: str,
) -> None:
    """Keep old integrated output until new data is ready to publish.

    Input is a mocked join result, optional old output, and an injected
    write error, unreadable pending file, wrong schema, or replacement
    error. Expect failure with unchanged old bytes or no new output;
    all temporary files disappear. Retrying publishes the exact source
    rows and schema. This catches destructive writes, bad publication,
    cleanup leaks, and broken retries after interrupted publication.
    """
    monkeypatch.chdir(tmp_path)
    target = Path("data/integrated/gradient_sports/101.parquet")
    old_bytes = None
    if existing:
        target.parent.mkdir(parents=True)
        pl.DataFrame({"marker": ["old"]}).write_parquet(target)
        old_bytes = target.read_bytes()
    monkeypatch.setattr(join, "possession_join", lambda _: joined_frame.lazy())
    original_sink = pl.LazyFrame.sink_parquet
    original_replace = Path.replace
    written: list[Path] = []

    def failed_sink(
        frame: pl.LazyFrame,
        path: str | Path,
        **kwargs: object,
    ) -> None:
        """Write partial bytes or a bad schema for failure tests.

        Input is a lazy frame and path. Record the path and inject the
        selected failure; otherwise write normally. This catches direct
        public overwrites and unchecked temporary output.
        """
        path = Path(path)
        written.append(path)
        if failure in ("write", "truncated"):
            path.write_bytes(b"partial integrated output")
            if failure == "write":
                raise OSError("simulated integrated write failure")
            return
        if failure == "schema":
            frame = frame.drop("player_id")
        original_sink(frame, path, **kwargs)

    def failed_replace(source: Path, destination: str | Path) -> Path:
        """Fail replacement after a fully validated pending write.

        Input is a pending file and public target. Raise OSError only
        in replacement mode, catching loss of old data at publication.
        """
        if failure == "replace":
            raise OSError("simulated integrated replacement failure")
        return original_replace(source, destination)

    with (
        patch.object(pl.LazyFrame, "sink_parquet", failed_sink),
        patch.object(Path, "replace", failed_replace),
    ):
        with pytest.raises((OSError, ValueError, pl.exceptions.PolarsError)):
            join.possession_load(101, overwrite=True)

    assert len(written) == 1
    assert written[0] != target
    if existing:
        assert target.read_bytes() == old_bytes
        assert list(target.parent.iterdir()) == [target]
    else:
        assert not target.exists()
        assert list(target.parent.iterdir()) == []
    assert join.possession_load(101, overwrite=True) == target
    assert_frame_equal(pl.read_parquet(target), joined_frame)
    assert list(target.parent.iterdir()) == [target]
