"""Regressions for player overlays on normalized production balls."""

from importlib import import_module
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from tempoctrl.visualize.coordinates import align_player_overlays


@pytest.mark.parametrize("module_name", [
    "tempoctrl.visualize.possessions", "tempoctrl.gradient_sports.viztools",
])
@pytest.mark.parametrize("with_direction", [False, True])
@pytest.mark.parametrize("as_directory", [False, True])
def test_both_loader_paths_align_players_and_preserve_balls(
    tmp_path: Path,
    module_name: str,
    with_direction: bool,
    as_directory: bool,
) -> None:
    """Align both teams through single-frame and multi-frame loaders.

    Three Parquet rows have L, R, and unknown directions. Their balls
    already use production orientation; player arrays use source
    orientation. Optionally omit direction for a legacy source view.
    Expect three rows with no joins or dropped observations, unchanged
    balls and confidence fields, and reflected players only on L rows
    when direction exists. Exercise both plotting modules' loaders and
    guard against missing projection metadata, double ball flips, or
    modifying the stored file.
    """
    source = pl.DataFrame({
        "game_id": [1] * 3, "framenum": [1, 2, 3],
        "dev_match_team_possession_id": ["T"] * 3,
        "dev_match_team_player_possession_id": ["P"] * 3,
        "attacking_team_direction": ["L", "R", None],
        "balls_smooth": [
            {"x": -10.0, "y": -5.0, "visibility": "VISIBLE"},
            {"x": 10.0, "y": 5.0, "visibility": "VISIBLE"},
            {"x": 10.0, "y": 5.0, "visibility": "VISIBLE"},
        ],
        "home_players_smooth": [[{
            "jerseyNum": "23", "x": 10.0, "y": 5.0,
            "confidence": "LOW", "visibility": "ESTIMATED",
        }]] * 3,
        "away_players_smooth": [[{
            "jerseyNum": "1", "x": 20.0, "y": -6.0,
            "confidence": "HIGH", "visibility": "VISIBLE",
        }]] * 3,
    })
    if not with_direction:
        source = source.drop("attacking_team_direction")
    directory = tmp_path / "dataset"
    directory.mkdir()
    path = directory / "frames.parquet"
    source.write_parquet(path)
    input_path = directory if as_directory else path
    original_bytes = path.read_bytes()
    module = import_module(module_name)
    frames = module._load_dev_frames(
        input_path, game_id=1, possession_ids="P", frame_ids=None,
        start_frame=None, end_frame=None,
    )
    assert len(frames) == 3
    assert frames["framenum"].tolist() == [1, 2, 3]
    for frame in [1, 2, 3]:
        single = module.load_dev_frame(
            input_path, game_id=1, possession_ids="P", frame_id=frame,
        )
        multiple = frames.iloc[frame - 1]
        sign = -1 if with_direction and frame == 1 else 1
        for row in [single, multiple]:
            home = row["home_players_smooth"][0]
            away = row["away_players_smooth"][0]
            assert (home["x"], home["y"]) == (10 * sign, 5 * sign)
            assert (away["x"], away["y"]) == (20 * sign, -6 * sign)
            assert home["confidence"] == "LOW"
            assert home["visibility"] == "ESTIMATED"
            assert row["balls_smooth"] == source["balls_smooth"][frame - 1]
    assert path.read_bytes() == original_bytes


def test_alignment_is_idempotent_and_does_not_mutate_player_records() -> None:
    """Rotate copied player fields once while preserving nulls/metadata.

    A left-attacking row contains one partial player coordinate, null
    home/away entries, and an already-normalized ball. Expect x=None,
    y=-4 on the copied player, unchanged source y=4 and ball fields,
    and identical coordinates after a second alignment. This catches
    nested input mutation, lost missing values, and repeated flips.
    """
    player = {"x": None, "y": 4.0, "confidence": "LOW"}
    source = pd.DataFrame({
        "attacking_team_direction": ["L", "L"],
        "home_players_smooth": [[player, None], None],
        "away_players_smooth": [[], None],
        "balls_smooth": [{"x": -2.0, "y": -4.0}, None],
    })
    once = align_player_overlays(source)
    twice = align_player_overlays(once)
    assert player["y"] == 4.0
    assert once.iloc[0]["home_players_smooth"] == [
        {"x": None, "y": -4.0, "confidence": "LOW"}, None,
    ]
    assert twice.iloc[0]["home_players_smooth"] == (
        once.iloc[0]["home_players_smooth"]
    )
    assert once.iloc[1]["home_players_smooth"] is None
    assert once.iloc[0]["away_players_smooth"] == []
    assert once.iloc[0]["balls_smooth"] == {"x": -2.0, "y": -4.0}
