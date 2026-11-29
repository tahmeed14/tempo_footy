"""Test optional gap handling through the possession plotting entry point."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import pytest

from tempoctrl.visualize.possessions import plot_dev_possession_movement


@pytest.mark.parametrize("max_gap", [None, 1])
def test_pass_trajectory_can_break_at_missing_frames(
    tmp_path: Path,
    max_gap: int | None,
) -> None:
    """Show missing frame intervals explicitly when the caller requests it.

    Four possession records have frame numbers 1, 2, 4, 5 and finite
    ball positions. Player lists are empty. Expect a NaN path break
    between 2 and 4 for max_gap=1 and four connected points by default.
    Catch invented trajectory continuity in source comparisons and
    unintended changes to existing plotting callers.
    """
    path = tmp_path / "possession.parquet"
    pl.DataFrame({
        "game_id": [1] * 4,
        "framenum": [1, 2, 4, 5],
        "dev_match_team_player_possession_id": ["p"] * 4,
        "dev_match_team_possession_id": ["t"] * 4,
        "possession_event_type": ["PA", None, None, None],
        "balls_smooth": [
            {"x": float(x), "y": 0.0, "visibility": "VISIBLE"}
            for x in (1, 2, 4, 5)
        ],
        "home_players_smooth": [None] * 4,
        "away_players_smooth": [None] * 4,
    }).write_parquet(path)
    figure, axis = plot_dev_possession_movement(
        path, game_id=1, possession_ids="p", pass_frame=1, end_frame=5,
        ball_trajectory_color="darkorange", max_ball_frame_gap=max_gap,
    )
    try:
        trajectory = next(
            line for line in axis.lines if line.get_color() == "darkorange"
        )
        values = list(trajectory.get_xdata())
        assert sum(math.isnan(value) for value in values) == (
            1 if max_gap == 1 else 0
        )
        assert [value for value in values if not math.isnan(value)] == [
            53.5, 54.5, 56.5, 57.5,
        ]
    finally:
        plt.close(figure)
