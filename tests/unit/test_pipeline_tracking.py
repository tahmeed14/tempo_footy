"""Test independent staging and processed tracking overwrite options."""

import bz2
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from pipelines.pipeline_tracking import run_pipeline
from tempoctrl.gradient_sports.ingest import stage_tracking


def _write_tracking_source(path: Path, frame_number: int) -> None:
    """Write one compressed tracking frame with a fixed timestamp.

    Input is a path and frame number. Expected JSONL has all required
    tracking columns and timestamp 1000, allowing a previously staged
    cache to remain current. This isolates forced overwrite behavior
    from automatic refresh triggered by newer source timestamps.
    """
    row = {
        "gameRefId": 101,
        "game_event_id": 1,
        "possession_event_id": 1,
        "frameNum": frame_number,
        "period": 1,
        "game_event": "PASS",
        "possession_event": "PA",
        "homePlayersSmoothed": [{"x": 1.0, "y": 2.0}],
        "awayPlayersSmoothed": [{"x": 3.0, "y": 4.0}],
        "ballsSmoothed": [{"x": 5.0, "y": 6.0}],
    }
    with bz2.open(path, "wt", encoding="utf-8") as source:
        source.write(json.dumps(row) + "\n")
    os.utime(path, (1000, 1000))


@pytest.mark.parametrize(
    ("options", "expected_stage", "expected_processed"),
    [
        (None, 10, 10),
        ({"overwrite_stage": False, "overwrite_processed": False}, 10, 99),
        ({"overwrite_stage": False, "overwrite_processed": True}, 10, 10),
        ({"overwrite_stage": True, "overwrite_processed": False}, 10, 99),
        ({"overwrite_stage": True, "overwrite_processed": True}, 10, 10),
    ],
)
def test_tracking_overwrite_options_control_each_layer_independently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    options: dict[str, bool] | None,
    expected_stage: int,
    expected_processed: int,
) -> None:
    """Keep cache reuse and processed replacement independent.

    Starting datasets:
        Stage an unchanged one-frame source at frame 10. Seed a prior
        processed file at frame 99. Exercise defaults or all flag pairs.

    Expected:
        No joins occur. The stage is rewritten only when forced, keeping
        frame 10. Processed output stays at frame 99 when overwrite is
        false, otherwise it contains the selected staged frame. Both
        files have one row; new processed outputs have ten columns.
        Returned paths and logs reflect the chosen actions.

    Guards against:
        Coupling flags, overwriting a disabled layer, changing default
        behavior, or reporting cache reuse when restaging was requested.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "custom.jsonl.bz2"
    _write_tracking_source(source, 10)
    staged = stage_tracking(101, raw_path=source)
    original_stage = staged.read_bytes()
    processed = Path("data/processed/gradient_sports/tracking/101.parquet")
    processed.parent.mkdir(parents=True)
    pl.DataFrame({"framenum": [99]}).write_parquet(processed)
    original_processed = processed.read_bytes()

    with (
        caplog.at_level(logging.INFO),
        patch.object(
            pl.LazyFrame, "sink_parquet", autospec=True,
            side_effect=pl.LazyFrame.sink_parquet,
        ) as sink,
    ):
        paths = run_pipeline(101, source, **(options or {}))

    assert paths == (staged, processed)
    assert pl.read_parquet(staged)["frameNum"].to_list() == [expected_stage]
    output = pl.read_parquet(processed)
    assert output["framenum"].to_list() == [expected_processed]
    forced_stage = bool(options and options["overwrite_stage"])
    processed_write = expected_processed != 99
    assert sink.call_count == int(forced_stage) + int(processed_write)
    if not forced_stage:
        assert staged.read_bytes() == original_stage
        assert "Loading staged tracking file:" in caplog.text
    else:
        assert "Processing raw tracking file" in caplog.text
    if expected_processed == 99:
        assert processed.read_bytes() == original_processed
    else:
        assert output.shape == (1, 10)
        assert output["game_id"].to_list() == [101]


def test_tracking_creates_missing_outputs_when_overwrite_is_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create missing artifacts with both overwrite flags disabled.

    Starting datasets:
        One compressed frame at the default raw match-101 path, without
        staged or processed outputs.

    Expected:
        No joins occur. Produce one staged row and one processed row
        with ten columns, frame number 30, and game ID 101. Return their
        standard relative paths without skipping or dropping the input.

    Guards against:
        Interpreting overwrite=False as permission to skip absent files.
    """
    monkeypatch.chdir(tmp_path)
    source = Path("data/raw/gradient_sports/tracking/101.jsonl.bz2")
    source.parent.mkdir(parents=True)
    _write_tracking_source(source, 30)

    staged, processed = run_pipeline(
        101, overwrite_stage=False, overwrite_processed=False
    )

    assert staged == Path("data/staged/gradient_sports/tracking/101.parquet")
    assert processed == Path(
        "data/processed/gradient_sports/tracking/101.parquet"
    )
    assert pl.read_parquet(staged).height == 1
    output = pl.read_parquet(processed)
    assert output.shape == (1, 10)
    assert output["framenum"].to_list() == [30]
    assert output["game_id"].to_list() == [101]


def test_tracking_pipeline_fills_leading_match_id_without_changing_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fill every processed frame's ID from a sparse tracking source.

    Starting datasets:
        Three compressed tracking frames numbered 10, 20, and 30 have
        gameRefId values null, 101.0, null and no previous outputs.

    Expected:
        Staging, scanning, transformation, and loading retain three rows
        in order. The raw stage keeps sparse Float64 IDs; the processed
        ten-column output has Int32 game_id 101 on every frame. No joins
        occur and no rows, known values, or unmatched frames disappear.

    Guards against:
        Losing leading frame identities, mutating raw staged data,
        rejecting valid sparse inputs, or reordering frames during fill.
    """
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "101.jsonl.bz2"
    _write_tracking_source(source, 10)
    with bz2.open(source, "rt", encoding="utf-8") as stream:
        template = json.loads(stream.readline())
    with bz2.open(source, "wt", encoding="utf-8") as stream:
        for number, game_id in [(10, None), (20, 101.0), (30, None)]:
            row = {**template, "gameRefId": game_id, "frameNum": number}
            stream.write(json.dumps(row) + "\n")

    staged, processed = run_pipeline(101, source)

    raw = pl.read_parquet(staged)
    assert raw["gameRefId"].to_list() == [None, 101.0, None]
    assert raw["frameNum"].to_list() == [10, 20, 30]
    output = pl.read_parquet(processed)
    assert output.shape == (3, 10)
    assert output.schema["game_id"] == pl.Int32
    assert output["game_id"].to_list() == [101, 101, 101]
    assert output["framenum"].to_list() == [10, 20, 30]
