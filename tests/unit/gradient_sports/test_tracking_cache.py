"""Test tracking cache provenance, reuse, and recovery."""

import bz2
import json
import os
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.ingest import (
    stage_tracking,
    tracking_stage_is_current,
)


def _write_source(path: Path, marker: str, timestamp: int = 1000) -> None:
    """Write one valid source row with controlled time and content.

    Input is a source path, marker, and timestamp. Expect one compressed
    match-101 row with Float64 ID. This isolates provenance changes from
    unrelated schema, identity, or filesystem-clock behavior.
    """
    with bz2.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"gameRefId": 101.0, "marker": marker}))
        stream.write("\n")
    os.utime(path, (timestamp, timestamp))


@pytest.fixture
def raw_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide isolated raw tracking data without existing outputs.

    Input is a temporary workspace. Expect source marker A at timestamp
    1000 and no stage. This prevents tests touching repository data.
    """
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "snapshot.jsonl.bz2"
    _write_source(path, "A")
    return path


def test_tracking_reuses_equivalent_source_without_parsing(
    raw_source: Path,
) -> None:
    """Reuse current data for equivalent relative and absolute paths.

    Input is one staged source, requested again using either spelling.
    Expect identical bytes and modification time, no JSONL parsing, and
    true freshness. This catches unnecessary reparsing or path aliases
    invalidating the same source.
    """
    staged = stage_tracking(101, raw_path=raw_source)
    original = staged.read_bytes()
    timestamp = staged.stat().st_mtime_ns
    with patch(
        "tempoctrl.gradient_sports.ingest.pl.scan_ndjson",
        side_effect=AssertionError("Current stage must avoid raw parsing"),
    ):
        assert tracking_stage_is_current(101, raw_path=raw_source)
        assert stage_tracking(101, raw_path=raw_source.name) == staged
    assert staged.read_bytes() == original
    assert staged.stat().st_mtime_ns == timestamp


def test_tracking_records_provenance_without_data_columns_or_sidecars(
    raw_source: Path,
) -> None:
    """Store source identity without changing tracking rows.

    Input is one match-101 source with marker A, staged three times.
    Expect version 1, resolved path, timestamp 1000000000000, and source
    byte size in metadata. Preserve the exact frame and one output file.
    This catches leaked metadata columns or accumulated sidecars/copies.
    """
    for _ in range(3):
        staged = stage_tracking(101, overwrite=True, raw_path=raw_source)
    metadata = pl.read_parquet_metadata(staged)
    assert metadata["tempoctrl.tracking_stage.version"] == "1"
    assert metadata["tempoctrl.tracking_stage.source_path"] == str(
        raw_source.resolve()
    )
    assert metadata["tempoctrl.tracking_stage.source_mtime_ns"] == (
        "1000000000000"
    )
    assert metadata["tempoctrl.tracking_stage.source_size"] == str(
        raw_source.stat().st_size
    )
    assert_frame_equal(
        pl.read_parquet(staged),
        pl.DataFrame({"gameRefId": [101.0], "marker": ["A"]}),
    )
    assert list(staged.parent.iterdir()) == [staged]


def test_tracking_refreshes_when_source_path_changes(raw_source: Path) -> None:
    """Reject a cache created from another otherwise identical source.

    Input is staged source A and a second path with identical bytes,
    timestamp, and size. Expect false freshness and one raw parse that
    records the second resolved path. This isolates the audited custom
    source-path collision from timestamp and size changes.
    """
    staged = stage_tracking(101, raw_path=raw_source)
    second = raw_source.with_name("second.jsonl.bz2")
    copy2(raw_source, second)
    assert not tracking_stage_is_current(101, raw_path=second)
    with patch(
        "tempoctrl.gradient_sports.ingest.pl.scan_ndjson",
        wraps=pl.scan_ndjson,
    ) as parser:
        assert stage_tracking(101, raw_path=second) == staged
    assert parser.call_count == 1
    assert pl.read_parquet_metadata(staged)[
        "tempoctrl.tracking_stage.source_path"
    ] == str(second.resolve())


@pytest.mark.parametrize("change", ["older", "newer", "size"])
def test_tracking_refreshes_changed_source_stats(
    raw_source: Path,
    change: str,
) -> None:
    """Detect changed sources even without a newer modification time.

    Input is staged marker A, replaced with marker B and an older/newer
    timestamp, or a different-size marker at the original timestamp.
    Expect false freshness followed by the exact replacement row and a
    reusable stage. This catches stale reuse based only on stage age.
    """
    staged = stage_tracking(101, raw_path=raw_source)
    old_size = raw_source.stat().st_size
    marker = "B" if change != "size" else "x" * 10000
    timestamp = {"older": 500, "newer": 2000, "size": 1000}[change]
    _write_source(raw_source, marker, timestamp)
    if change == "size":
        assert raw_source.stat().st_size != old_size
    assert not tracking_stage_is_current(101, raw_path=raw_source)
    assert stage_tracking(101, raw_path=raw_source) == staged
    assert_frame_equal(
        pl.read_parquet(staged),
        pl.DataFrame({"gameRefId": [101.0], "marker": [marker]}),
    )
    assert tracking_stage_is_current(101, raw_path=raw_source)


@pytest.mark.parametrize("existing_stage", [False, True])
@pytest.mark.parametrize(
    "failure", ["write", "truncated", "identity", "replace"]
)
def test_tracking_stage_failure_preserves_old_data_and_allows_retry(
    raw_source: Path,
    existing_stage: bool,
    failure: str,
) -> None:
    """Publish only validated tracking stages and preserve prior data.

    Input is marker A, optionally staged, then replacement marker B.
    Inject partial bytes and a write error, truncated bytes without an
    error, wrong-match Parquet, or a replacement error.
    Expect the original stage to remain byte-for-byte unchanged, or no
    stage when initially absent. All temporary files must disappear.
    An ordinary retry must publish marker B and a reusable cache. This
    catches destructive overwrites, invalid publication, leaked copies,
    and retries reusing an interrupted or wrong-match file.
    """
    staged = Path("data/staged/gradient_sports/tracking/101.parquet")
    old_bytes = None
    if existing_stage:
        stage_tracking(101, raw_path=raw_source)
        old_bytes = staged.read_bytes()
    _write_source(raw_source, "B", timestamp=500)
    original_sink = pl.LazyFrame.sink_parquet
    write_targets: list[Path] = []

    def failed_sink(
        frame: pl.LazyFrame,
        path: str | Path,
        **kwargs: object,
    ) -> None:
        """Inject the selected failure into a pending tracking file.

        Input is a lazy frame and destination. Record the temporary
        path, then write partial bytes, a wrong-match frame, or normal
        data for the replacement-error case. This catches writes to the
        public stage before validation and atomic publication.
        """
        destination = Path(path)
        write_targets.append(destination)
        if failure in ("write", "truncated"):
            destination.write_bytes(b"partial tracking parquet")
            if failure == "write":
                raise OSError("simulated tracking write failure")
            return
        if failure == "identity":
            frame = pl.DataFrame(
                {"gameRefId": [202.0], "marker": ["wrong"]}
            ).lazy()
        original_sink(frame, path, **kwargs)

    original_replace = Path.replace

    def failed_replace(source: Path, target: str | Path) -> Path:
        """Fail final replacement without touching the public stage.

        Input is a pending file and target. In replacement mode raise
        OSError; otherwise publish normally. This tests failure after a
        complete validated write, rather than during serialization.
        """
        if failure == "replace":
            raise OSError("simulated tracking replacement failure")
        return original_replace(source, target)

    with (
        patch.object(pl.LazyFrame, "sink_parquet", failed_sink),
        patch.object(Path, "replace", failed_replace),
    ):
        with pytest.raises((OSError, ValueError, pl.exceptions.PolarsError)):
            stage_tracking(101, overwrite=True, raw_path=raw_source)

    assert len(write_targets) == 1
    assert write_targets[0] != staged
    if existing_stage:
        assert staged.read_bytes() == old_bytes
        assert list(staged.parent.iterdir()) == [staged]
    else:
        assert not staged.exists()
        assert list(staged.parent.iterdir()) == []
    assert stage_tracking(101, raw_path=raw_source) == staged
    assert_frame_equal(
        pl.read_parquet(staged),
        pl.DataFrame({"gameRefId": [101.0], "marker": ["B"]}),
    )
    assert tracking_stage_is_current(101, raw_path=raw_source)
    assert list(staged.parent.iterdir()) == [staged]


@pytest.mark.parametrize(
    "cache_kind", ["legacy", "empty", "invalid", "truncated"]
)
def test_tracking_rebuilds_legacy_and_unreadable_caches_once(
    raw_source: Path,
    cache_kind: str,
) -> None:
    """Recover legacy or unreadable stages through ordinary calls.

    Input is valid raw marker A and a newer cache with no provenance,
    zero bytes, invalid bytes, or a broken Parquet footer. Expect false
    freshness, one parse to repair the file, then reuse without parsing.
    Preserve source values and leave one stage. This catches corrupt
    caches blocking retries and legacy files being rebuilt every run.
    """
    staged = stage_tracking(101, raw_path=raw_source)
    if cache_kind == "legacy":
        pl.DataFrame({"gameRefId": [101.0], "marker": ["old"]}).write_parquet(
            staged
        )
    else:
        contents = {"empty": b"", "invalid": b"broken", "truncated": b"PAR1"}
        staged.write_bytes(contents[cache_kind])
    assert not tracking_stage_is_current(101, raw_path=raw_source)
    with patch(
        "tempoctrl.gradient_sports.ingest.pl.scan_ndjson",
        wraps=pl.scan_ndjson,
    ) as parser:
        assert stage_tracking(101, raw_path=raw_source) == staged
        assert stage_tracking(101, raw_path=raw_source) == staged
    assert parser.call_count == 1
    assert_frame_equal(
        pl.read_parquet(staged),
        pl.DataFrame({"gameRefId": [101.0], "marker": ["A"]}),
    )
    assert list(staged.parent.iterdir()) == [staged]
