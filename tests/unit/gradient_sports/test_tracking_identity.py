"""Test tracking source and cache match identity validation."""

import bz2
import json
import os
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.ingest import (
    resolve_tracking_paths,
    stage_tracking,
    tracking_stage_is_current,
)


def _write_source(path: Path, rows: list[dict[str, object]]) -> None:
    """Write isolated tracking rows with a predictable source timestamp.

    Input is a path and JSON-compatible rows. Expect compressed JSONL
    at timestamp 1000, allowing a newer cache in identity tests. This
    avoids production data and uncontrolled freshness comparisons.
    """
    with bz2.open(path, "wt", encoding="utf-8") as source:
        for row in rows:
            source.write(json.dumps(row) + "\n")
    os.utime(path, (1000, 1000))


@pytest.mark.parametrize("known_id", [101, 101.0, "101"])
@pytest.mark.parametrize("requested_id", [101, "101"])
def test_tracking_accepts_sparse_matching_ids_without_changing_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    known_id: int | float | str,
    requested_id: int | str,
) -> None:
    """Accept sparse matching IDs without filling or changing raw rows.

    Input has three rows with IDs null, 101, null and markers 3, 1, 2.
    The known ID is integer, Float64, or canonical String. Expect exact
    source values, dtypes, nulls, and order in the stage, and a reusable
    cache. This catches rejecting provider floats/nulls or modifying raw
    data while validating identity.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "snapshot.jsonl.bz2"
    rows = [
        {"gameRefId": None, "marker": 3},
        {"gameRefId": known_id, "marker": 1},
        {"gameRefId": None, "marker": 2},
    ]
    _write_source(source, rows)

    staged = stage_tracking(requested_id, raw_path=source)

    assert_frame_equal(pl.read_parquet(staged), pl.DataFrame(rows))
    assert tracking_stage_is_current(requested_id, raw_path=source)


@pytest.mark.parametrize("existing_cache", [False, True])
@pytest.mark.parametrize(
    "rows",
    [
        [{"gameRefId": 202.0}],
        [{"gameRefId": 101.0}, {"gameRefId": 202.0}],
        [{"gameRefId": 101.5}],
        [{"gameRefId": True}],
        [{"gameRefId": None}],
        [{"marker": 1}],
    ],
)
def test_invalid_tracking_identity_never_replaces_existing_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_cache: bool,
    rows: list[dict[str, object]],
) -> None:
    """Reject invalid source identity before publishing any staged data.

    Input has a wrong, mixed, fractional, Boolean, all-null, or missing
    gameRefId, optionally replacing a valid stage. Expect ValueError and
    unchanged old bytes, or no stage for a fresh request. This catches
    mislabeled output and destruction of a valid cache by bad input.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "snapshot.jsonl.bz2"
    staged = Path("data/staged/gradient_sports/tracking/101.parquet")
    old_bytes = None
    if existing_cache:
        _write_source(source, [{"gameRefId": 101.0, "marker": 7}])
        stage_tracking(101, raw_path=source)
        old_bytes = staged.read_bytes()
    _write_source(source, rows)

    with pytest.raises(ValueError):
        stage_tracking(101, overwrite=True, raw_path=source)

    if existing_cache:
        assert staged.read_bytes() == old_bytes
    else:
        assert not staged.parent.exists()


def test_tracking_rejects_conflicting_numeric_filename_even_with_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject another match's numeric source before reusing a cache.

    Input is a valid match-101 cache and a requested 202.jsonl.bz2 path.
    Expect the resolver, freshness check, and stage call to raise a
    filename mismatch without changing old bytes. This catches bypassing
    filename validation merely because a reusable stage already exists.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "101.jsonl.bz2"
    _write_source(source, [{"gameRefId": 101.0}])
    staged = stage_tracking(101, raw_path=source)
    old_bytes = staged.read_bytes()
    conflicting = tmp_path / "202.jsonl.bz2"
    _write_source(conflicting, [{"gameRefId": 202.0}])

    for function in (
        resolve_tracking_paths, tracking_stage_is_current, stage_tracking
    ):
        with pytest.raises(ValueError, match="filename match ID mismatch"):
            function(101, raw_path=conflicting)
    assert staged.read_bytes() == old_bytes


@pytest.mark.parametrize(
    "cache_kind", ["wrong", "mixed", "null", "missing", "empty"]
)
def test_tracking_repairs_cached_match_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cache_kind: str,
) -> None:
    """Restage caches that cannot establish the requested match.

    Input is valid raw match 101 and a newer cache with a wrong, mixed,
    all-null, missing, or empty gameRefId column. Expect freshness=False
    followed by automatic repair to raw values. This catches trusting
    a cache's filename and timestamp without inspecting known match IDs.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "snapshot.jsonl.bz2"
    _write_source(source, [{"gameRefId": 101.0, "marker": 7}])
    staged = stage_tracking(101, raw_path=source)
    cached_metadata = pl.read_parquet_metadata(staged)
    ids = {
        "wrong": [202.0], "mixed": [101.0, 202.0], "null": [None],
        "empty": [],
    }
    cache = (
        pl.DataFrame({"marker": [0]}) if cache_kind == "missing"
        else pl.DataFrame({"gameRefId": pl.Series(
            ids[cache_kind], dtype=pl.Float64
        )})
    )
    cache.write_parquet(staged, metadata=cached_metadata)

    assert not tracking_stage_is_current(101, raw_path=source)
    assert stage_tracking(101, raw_path=source) == staged
    assert_frame_equal(
        pl.read_parquet(staged),
        pl.DataFrame({"gameRefId": [101.0], "marker": [7]}),
    )
