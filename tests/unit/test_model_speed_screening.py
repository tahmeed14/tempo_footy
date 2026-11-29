"""Check production whole-possession speed restrictions and curation."""

from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from tempoctrl.model.load import load_curated_model_df
from tempoctrl.model.transform import (
    MODEL_POSSESSION_KEYS,
    filter_possessions_by_segment_speed,
    transform_model_data,
)


def _model_rows() -> pl.DataFrame:
    """Provide seven rows isolating ownership and threshold boundaries.

    Shared labels span games and team possessions, while other rows
    test exact BST 40, zero BST, a synthetic endpoint, and BST 39.99.
    Expect only three rows after both screens; catch key collisions.
    """
    return pl.DataFrame({
        "game_id": [1, 2, 1, 1, 1, 1, 1],
        "match_team_possession_id": ["A", "A", "B", "A", "A", "A", "A"],
        "match_team_player_possession_id": [
            "shared", "shared", "shared", "cap", "zero", "pass", "valid",
        ],
        "ball_speed_tempo_player": [10.0, 30.0, 20.0, 40.0, 0.0, 5.0, 39.99],
        "starting_pitch_third": ["Middle"] * 7,
        "setpiecetype": ["Open Play"] * 7,
        "first_touch_ballheight": ["Ground"] * 7,
        "first_touch_defender_pressure_type": ["No Pressure"] * 7,
        "defender_num_challenges": [0] * 7,
        "player_possession_group": ["Midfielder"] * 7,
        "game_period": ["1"] * 7,
        "player_possession_sequence_number": list(range(1, 8)),
    })


def _frame_rows() -> pl.DataFrame:
    """Provide finite movements and misleading source/invalid records.

    Inferred A/shared has two rows including exactly 200; a synthetic
    A/pass endpoint has 201. Valid-only flags exclude both possessions.
    NaN, infinity, nulls, and nonpositive intervals must not flag valid.
    Catch source-ID attribution, strict >200, and invalid-row screening.
    """
    return pl.DataFrame({
        "game_id": [1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "dev_match_team_possession_id": ["A", "A", "A", "B"] + ["A"] * 8,
        "dev_match_team_player_possession_id": [
            "shared", "shared", "shared", "shared", "cap", "pass",
            "valid", "valid", "valid", "valid", "valid", "valid",
        ],
        "match_team_player_possession_id": ["misleading_source_id"] * 12,
        "ball_speed": [
            10.0, 200.0, 199.99, 150.0, 10.0, 201.0, 100.0, 300.0,
            300.0, float("inf"), float("nan"), None,
        ],
        "ball_displacement": [1.0] * 7 + [float("inf")] + [1.0] * 4,
        "delta_frame": [1] * 8 + [0, 1, 1, 1],
        "is_synthetic_pass_end": [False] * 5 + [True] + [False] * 6,
    })


def test_loader_applies_both_screens_before_standardization(
    tmp_path: Path,
) -> None:
    """Curate saved model/frame inputs without mutating upstream data.

    Seven model rows and twelve movements yield three retained rows.
    Match full curated values and schema to explicit retained inputs,
    including refreshed sequence z scores; check unchanged file bytes.
    Exercise loading, inferred-owner screening, BST filtering, enums,
    and standardization. Catch frame-only deletion, duplicate joins,
    cross-game exclusion, stale scaling, and upstream overwrites.
    """
    model = _model_rows()
    model_path = tmp_path / "model.parquet"
    frame_path = tmp_path / "frames.parquet"
    model.write_parquet(model_path)
    _frame_rows().write_parquet(frame_path)
    before = [path.read_bytes() for path in (model_path, frame_path)]
    actual = load_curated_model_df(model_path, frame_path=frame_path)
    expected = transform_model_data(model[[1, 2, 6]], upper_tempo_mps=None)
    assert_frame_equal(actual, expected)
    assert actual["ball_speed_tempo_player"].to_list() == [30.0, 20.0, 39.99]
    assert actual["player_possession_sequence_log_z"].mean() == pytest.approx(
        0, abs=1e-12,
    )
    assert actual["player_possession_sequence_log_z"].std() == pytest.approx(1)
    assert before == [path.read_bytes() for path in (model_path, frame_path)]


def test_missing_movement_coverage_is_an_error() -> None:
    """Reject incomplete frame inputs rather than treating them as safe.

    One model possession has no finite movement under its full key.
    Expect a descriptive error; catch stale files bypassing screening.
    """
    model = _model_rows().slice(1, 1).lazy()
    frames = _frame_rows().filter(pl.col("game_id") != 2).lazy()
    with pytest.raises(ValueError, match="Missing finite movement segments"):
        filter_possessions_by_segment_speed(model, frames)


@pytest.mark.parametrize("cutoff", [0, -1, True, float("inf"), float("nan")])
def test_invalid_segment_limits_are_rejected(cutoff: float) -> None:
    """Reject invalid segment rules before evaluating possession data.

    Complete model/frame fixtures accompany nonpositive, boolean, or
    nonfinite limits. Expect ValueError; catch ineffective guard rules.
    """
    with pytest.raises(ValueError, match="finite and positive"):
        filter_possessions_by_segment_speed(
            _model_rows().lazy(), _frame_rows().lazy(),
            upper_segment_speed_mps=cutoff,
        )


def test_explicit_historical_override_needs_no_frame_data(
    tmp_path: Path,
) -> None:
    """Allow intentional historical curation without segment screening.

    Seven model rows and a missing frame path are given with explicit
    BST <25 and segment screening disabled. Expect the original three
    context-eligible rows under 25, without reading frame data. Catch
    hidden new restrictions in explicit sensitivity reproductions.
    """
    path = tmp_path / "model.parquet"
    model = _model_rows()
    model.write_parquet(path)
    actual = load_curated_model_df(
        path, frame_path=tmp_path / "absent.parquet",
        upper_tempo_mps=25, upper_segment_speed_mps=None,
    )
    expected = transform_model_data(model, upper_tempo_mps=25)
    assert_frame_equal(actual, expected)
    assert actual.height == 3
    assert actual.select(MODEL_POSSESSION_KEYS).n_unique() == 3
