"""Test joins between tracking and event data."""

from pathlib import Path

import polars as pl
import pytest

from tempoctrl.gradient_sports import join as join_module
from tempoctrl.gradient_sports.event_eligibility import (
    TRACKING_ELIGIBILITY_COLUMNS,
)


def _tracking_rows() -> pl.LazyFrame:
    """Provide two matching frames and one unmatched tracking frame."""
    return pl.DataFrame(
        {
            "game_id": [10514, 10514, 10514],
            "game_event_id": [10, 20, 30],
            "possession_event_id": [100, 200, 300],
            "frame_number": [1, 2, 3],
        }
    ).lazy()


def _event_rows(duplicate: bool = False) -> pl.LazyFrame:
    """Provide current event fields, optionally duplicating a join key.
    """
    game_events = [10, 10, 20] if duplicate else [10, 20]
    possession_events = [100, 100, 200] if duplicate else [100, 200]
    event_types = ["PASS", "OUT", "SHOT"] if duplicate else ["PASS", "SHOT"]
    count = len(game_events)
    return pl.DataFrame(
        {
            "game_id": [10514] * count,
            "game_event_id": game_events,
            "possession_event_id": possession_events,
            "formattedgameclock": ["00:10"] * count,
            "match_team_possession_id": ["team_1"] * count,
            "match_team_player_possession_id": ["player_1"] * count,
            "team_possession_start": [False] * count,
            "player_id": [11] * count,
            "team_id": [1] * count,
            "setpiecetype": ["O"] * count,
            "event_number": list(range(1, count + 1)),
            "game_event_type": event_types,
            "possession_event_type": ["PA"] * count,
            "successful_pass_or_cross": [True] * count,
            "initialnonevent": [False] * count,
            "nonevent": [False] * count,
            "unneeded_source_field": ["discard"] * count,
        }
    ).lazy()


def test_valid_many_to_one_join_preserves_existing_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Preserve all tracking rows through event enrichment.

    Three tracking frames and two unique events must yield three rows,
    including null event fields on the unmatched frame. This catches
    accidental inner joins, dropped rows, and leaked source columns.
    """
    events = _event_rows()
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(
        join_module, "scan_tracking", lambda _: _tracking_rows()
    )
    monkeypatch.setattr(join_module, "JOIN_ISSUES_DIR", tmp_path)

    result = join_module.possession_join(10514).collect()

    assert result.height == 3
    assert set(result.columns) == {
        *join_module.KEEP_EVENT_COLUMNS,
        *TRACKING_ELIGIBILITY_COLUMNS,
        "frame_number",
    }
    assert result.sort("frame_number").select(
        "frame_number", "game_event_type", "player_id"
    ).rows() == [(1, "PASS", 11), (2, "SHOT", 11), (3, None, None)]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("column", join_module.JOIN_KEYS)
@pytest.mark.parametrize(
    "invalid", [10.9, -10.9, float("nan"), float("inf"), -float("inf")]
)
@pytest.mark.parametrize(
    "tracking_dtype", [pl.Int32, pl.Int64, pl.Float64, pl.String]
)
def test_join_rejects_fractional_and_nonfinite_event_ids(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    column: str,
    invalid: float,
    tracking_dtype: pl.DataType,
) -> None:
    """Reject invalid event IDs before they can match a tracking key.

    Input has two event rows, one invalid Float64 value in the chosen
    join key, and three tracking frames using integer, float, or String
    keys. Expect InvalidOperationError before returning a joined result
    and no duplicate-key diagnostic files. This catches truncating IDs,
    accepting non-finite values, guarding only one key, or relying on an
    integer target dtype to reject invalid values.
    """
    source = _event_rows().collect().with_columns(
        pl.Series(column, [invalid, 20.0], dtype=pl.Float64)
    ).lazy()
    tracking = _tracking_rows().cast(
        {key: tracking_dtype for key in join_module.JOIN_KEYS}
    )
    monkeypatch.setattr(join_module, "scan_events", lambda _: source)
    monkeypatch.setattr(join_module, "scan_tracking", lambda _: tracking)
    monkeypatch.setattr(join_module, "JOIN_ISSUES_DIR", tmp_path)

    with pytest.raises(pl.exceptions.InvalidOperationError):
        join_module.possession_join(10514)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("tracking_dtype", [pl.Int32, pl.Int64, pl.String])
def test_join_accepts_whole_float_ids_and_preserves_null_key_matches(
    monkeypatch: pytest.MonkeyPatch,
    tracking_dtype: pl.DataType,
) -> None:
    """Keep matching, unmatched, and null-key tracking frames intact.

    Starting datasets:
        Two events use Float64 join keys, including a missing possession
        event ID on the second event. Three tracking frames use the
        matching integer or String schema, the same null key, and one
        unmatched key.

    Expected:
        The many-to-one left join retains three rows and all tracking
        keys with their original dtypes. Frames 1 and 2 match PASS and
        SHOT with player 11; frame 3 retains null event annotations.
        Source keys are coalesced and no rows multiply or disappear.

    Guards against:
        Rejecting whole floats, breaking canonical String matches,
        dropping null-key matches, or changing output key dtypes.
    """
    source = _event_rows().with_columns(
        pl.col(key).cast(pl.Float64) for key in join_module.JOIN_KEYS
    ).with_columns(
        pl.Series("possession_event_id", [100.0, None], dtype=pl.Float64)
    )
    tracking = _tracking_rows().with_columns(
        pl.Series("possession_event_id", [100, None, 300], dtype=pl.Int64)
    ).cast({key: tracking_dtype for key in join_module.JOIN_KEYS})
    monkeypatch.setattr(join_module, "scan_events", lambda _: source)
    monkeypatch.setattr(join_module, "scan_tracking", lambda _: tracking)

    result = join_module.possession_join(10514).collect()

    assert result.height == 3
    assert all(
        result.schema[key] == tracking_dtype for key in join_module.JOIN_KEYS
    )
    assert result.sort("frame_number").select(
        "frame_number", "game_event_type", "player_id"
    ).rows() == [(1, "PASS", 11), (2, "SHOT", 11), (3, None, None)]


@pytest.mark.parametrize("column", join_module.JOIN_KEYS)
@pytest.mark.parametrize("invalid", [-2147483649.0, 2147483648.0])
def test_join_keeps_strict_target_overflow_checks(
    monkeypatch: pytest.MonkeyPatch,
    column: str,
    invalid: float,
) -> None:
    """Reject whole-number IDs outside the tracking key's integer range.

    Input is Float64 event data with one key outside Int32 range and
    Int32 tracking keys. Expect InvalidOperationError on overflow,
    rather than a different key or null. This catches weakening
    strict overflow behavior while accepting legitimate float IDs.
    """
    source = _event_rows().with_columns(pl.lit(invalid).alias(column))
    tracking = _tracking_rows().cast(
        {key: pl.Int32 for key in join_module.JOIN_KEYS}
    )
    monkeypatch.setattr(join_module, "scan_events", lambda _: source)
    monkeypatch.setattr(join_module, "scan_tracking", lambda _: tracking)

    with pytest.raises(pl.exceptions.InvalidOperationError):
        join_module.possession_join(10514)


def test_failed_many_to_one_join_saves_duplicate_event_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject row multiplication and save the offending event keys.

    Two events share one tracking key. The join must raise and write
    exactly those two events with a UInt32 key count of two, catching
    silent many-to-many expansion or incomplete diagnostics.
    """
    events = _event_rows(duplicate=True)
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(
        join_module, "scan_tracking", lambda _: _tracking_rows()
    )
    monkeypatch.setattr(join_module, "JOIN_ISSUES_DIR", tmp_path)

    with pytest.raises(pl.exceptions.ComputeError, match="m:1 validation"):
        join_module.possession_join(10514)

    diagnostic_path = tmp_path / "10514_duplicate_event_rows.parquet"
    assert diagnostic_path.is_file()
    diagnostics = pl.read_parquet(diagnostic_path)
    assert diagnostics.height == 2
    assert diagnostics.select(
        "game_id", "game_event_id", "possession_event_id",
        "game_event_type", "join_key_count",
    ).rows() == [
        (10514, 10, 100, "PASS", 2),
        (10514, 10, 100, "OUT", 2),
    ]
    assert diagnostics.schema["join_key_count"] == pl.UInt32


def test_join_validation_leaves_tracking_unread_until_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Read tracking once when publishing a validated event join.

    Two unique events enrich three tracking frames, including one
    unmatched frame. Building the join must read no tracking batches;
    publishing must read one batch and write three rows with all event
    columns and frame_number. PASS and SHOT match player 11, while the
    unmatched frame retains null annotations. This exercises validation,
    the real left join, and publication, catching a repeated join scan.
    """
    monkeypatch.chdir(tmp_path)
    tracking_reads: list[int] = []

    def record_tracking_read(frame: pl.DataFrame) -> pl.DataFrame:
        """Record a three-row tracking batch and return it unchanged.

        Expect no calls during validation and one during execution,
        catching an eager tracking read before publication.
        """
        tracking_reads.append(frame.height)
        return frame

    events = _event_rows()
    tracking = _tracking_rows().map_batches(record_tracking_read)
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(join_module, "scan_tracking", lambda _: tracking)

    join_module.possession_join(10514)
    assert tracking_reads == []

    target = join_module.possession_load(10514)
    result = pl.read_parquet(target)

    assert tracking_reads == [3]
    assert result.height == 3
    assert set(result.columns) == {
        *join_module.KEEP_EVENT_COLUMNS,
        *TRACKING_ELIGIBILITY_COLUMNS, "frame_number",
    }
    assert result.sort("frame_number").select(
        "frame_number", "game_event_type", "player_id"
    ).rows() == [(1, "PASS", 11), (2, "SHOT", 11), (3, None, None)]


@pytest.mark.parametrize("null_possession", [False, True])
@pytest.mark.parametrize("string_keys", [False, True])
def test_duplicate_normalized_event_keys_fail_without_reading_tracking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    null_possession: bool,
    string_keys: bool,
) -> None:
    """Reject duplicate normalized keys, including null-key groups.

    Three events include two identical composite keys, optionally with
    null possession IDs or differently formatted String event IDs that
    both normalize to 10. Expect a validation error and exactly the two
    offending diagnostic rows without reading tracking. This catches
    checking raw keys, ignoring null groups, or executing the full join.
    """
    events = _event_rows(duplicate=True)
    if null_possession:
        events = events.with_columns(
            pl.Series("possession_event_id", [None, None, 200], pl.Int64)
        )
    if string_keys:
        events = events.with_columns(
            pl.Series("game_event_id", ["010", "10", "20"])
        )

    def fail_tracking_read(frame: pl.DataFrame) -> pl.DataFrame:
        """Fail on any tracking batch during invalid-event validation.

        Input would be three tracking rows; expect no calls because
        duplicate events must fail first. Catch unnecessary join work.
        """
        raise AssertionError("Tracking must remain unread")

    tracking = _tracking_rows().map_batches(fail_tracking_read)
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(join_module, "scan_tracking", lambda _: tracking)
    monkeypatch.setattr(join_module, "JOIN_ISSUES_DIR", tmp_path)

    with pytest.raises(pl.exceptions.ComputeError, match="m:1 validation"):
        join_module.possession_join(10514)

    result = pl.read_parquet(
        tmp_path / "10514_duplicate_event_rows.parquet"
    )
    assert result.select("game_event_id", "join_key_count").rows() == [
        (10, 2), (10, 2),
    ]
    assert result["possession_event_id"].to_list() == (
        [None, None] if null_possession else [100, 100]
    )


@pytest.mark.parametrize("distinct_key", join_module.JOIN_KEYS)
def test_uniqueness_check_uses_the_complete_composite_key(
    monkeypatch: pytest.MonkeyPatch,
    distinct_key: str,
) -> None:
    """Accept event pairs differing in any one composite-key column.

    Two events share two key values and differ in the chosen third key.
    Three tracking frames must still yield three rows, with only frame 1
    matching PASS/player 11 and the others unmatched. This catches
    omitting a key and falsely rejecting legitimate unique events.
    """
    events = _event_rows(duplicate=True).head(2).with_columns(
        pl.col(distinct_key) + pl.int_range(0, pl.len())
    )
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(
        join_module, "scan_tracking", lambda _: _tracking_rows()
    )

    result = join_module.possession_join(10514).collect()

    assert result.sort("frame_number").select(
        "frame_number", "game_event_type", "player_id"
    ).rows() == [(1, "PASS", 11), (2, None, None), (3, None, None)]


def test_empty_events_preserve_all_unmatched_tracking_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow an empty event table and preserve tracking rows and schema.

    Zero typed events and three tracking frames must yield three rows
    with null event annotations and every selected event column. This
    catches rejecting an empty uniqueness check or dropping tracking.
    """
    events = _event_rows().head(0)
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(
        join_module, "scan_tracking", lambda _: _tracking_rows()
    )

    result = join_module.possession_join(10514).collect()

    assert set(result.columns) == {
        *join_module.KEEP_EVENT_COLUMNS,
        *TRACKING_ELIGIBILITY_COLUMNS, "frame_number",
    }
    assert result.sort("frame_number").select(
        "frame_number", "game_event_type", "player_id"
    ).rows() == [(1, None, None), (2, None, None), (3, None, None)]


def test_diagnostic_failure_preserves_duplicate_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retain the duplicate-key error if saving diagnostics fails.

    Three events contain a duplicate key, and the diagnostic directory
    is blocked by a regular file. Expect the original validation error
    with a diagnostic-failure note, catching a masked validation error.
    """
    blocked_directory = tmp_path / "blocked"
    blocked_directory.write_text("existing file")
    events = _event_rows(duplicate=True)
    monkeypatch.setattr(join_module, "scan_events", lambda _: events)
    monkeypatch.setattr(
        join_module, "scan_tracking", lambda _: _tracking_rows()
    )
    monkeypatch.setattr(join_module, "JOIN_ISSUES_DIR", blocked_directory)

    with pytest.raises(
        pl.exceptions.ComputeError, match="m:1 validation"
    ) as error:
        join_module.possession_join(10514)

    assert any(
        "Could not save join-validation diagnostics" in note
        for note in error.value.__notes__
    )
    assert blocked_directory.read_text() == "existing file"
