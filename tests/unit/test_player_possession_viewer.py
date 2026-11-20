"""Regressions for team-relative tracking and pass boundary playback."""

import json
from pathlib import Path

import polars as pl
import pytest

from tempoctrl.gradient_sports.viewer_data import load_possession_frames
from tempoctrl.gradient_sports.viewer_data import load_possession_index
from tempoctrl.visualize.player_possession import possession_payload
from tempoctrl.visualize.player_possession import visualize_player_possession


def _player(jersey: str, x: float = 1.0) -> dict:
    """Create a synthetic visible tracking player."""
    return {"jerseyNum": jersey, "x": x, "y": 2.0,
            "visibility": "VISIBLE"}


def _frames() -> pl.DataFrame:
    """Create an unsorted sequence with a pass and duplicate reception."""
    return pl.DataFrame({
        "game_id": [1, 1, 1, 1],
        "framenum": [12, 10, 11, 12],
        "match_team_possession_id": ["team"] * 4,
        "match_team_player_possession_id": ["B", "A", None, "B"],
        "successful_pass_or_cross": [False, True, False, False],
        "home_players_smooth": [[_player("9"), _player("4")]] * 4,
        "away_players_smooth": [[_player("9", 20.0)]] * 4,
        "balls_smooth": [
            {"x": 3.0, "y": 4.0, "visibility": "VISIBLE"}
        ] * 4,
    })


def test_delivery_includes_unique_shared_endpoint(tmp_path: Path) -> None:
    """Behavior: preserve flight and one shared pass endpoint.

    Input: four unsorted event/tracking rows, A passing to B at frame 12
    with a null flight frame and a duplicate B annotation.
    Expected: A gets frames 10, 11, 12; B retains just frame 12, with
    unchanged ball/player coordinates and one synthetic endpoint for A.
    Guards against: filtering before propagation, duplicate frames, and
    rotating only the ball during visualization.
    """
    path = tmp_path / "1.parquet"
    _frames().write_parquet(path)
    passer = load_possession_frames(path, "A")
    receiver = load_possession_frames(path, "B")
    assert passer["framenum"].to_list() == [10, 11, 12]
    assert passer["is_synthetic_pass_end"].to_list() == [False, False, True]
    assert receiver["framenum"].to_list() == [12]
    assert passer["balls_smooth"][-1]["x"] == 3.0
    assert passer["home_players_smooth"][-1][0]["x"] == 1.0
    with pytest.raises(ValueError, match="No tracking frames"):
        load_possession_frames(path, "unknown")


def test_catalogue_preserves_unmatched_spells(tmp_path: Path) -> None:
    """Join summary, event identities, and roster without losing spells.

    Starting datasets: two summary spells, duplicate event rows for A,
    no event for B, and one roster player on each team.
    Expected cardinality: one row per summary (two total), with player,
    shirt number and opponent columns; B retains null identity fields.
    Known values: A is Home Player, shirt 9, facing Away Team.
    Components: catalogue event aggregation and validated roster joins.
    Guards against: many-to-many duplication and silent inner-join loss.
    """
    analysis = tmp_path / "analysis"
    events = tmp_path / "processed/gradient_sports/events"
    roster = tmp_path / "curated/gradient_sports/metadata_lookup"
    for directory in (analysis, events, roster):
        directory.mkdir(parents=True)
    pl.DataFrame({
        "game_id": [1, 1],
        "match_team_player_possession_id": ["A", "B"],
        "start_frame": [10, 20],
    }).write_parquet(analysis / "player_possessions.parquet")
    pl.DataFrame({
        "game_id": [1, 1],
        "match_team_player_possession_id": ["A", "A"],
        "player_id": [100, 100], "team_id": [10, 10],
        "playername": ["Home Player"] * 2,
        "teamname": ["Home Team"] * 2, "hometeam": [True, True],
        "formattedgameclock": ["00:01", "00:02"],
    }).write_parquet(events / "1.parquet")
    pl.DataFrame({
        "game_id": [1, 1], "player_id": [100, 200],
        "team_id": [10, 20], "opponent_id": [20, 10],
        "team_name": ["Home Team", "Away Team"],
        "shirt_number": [9, 9],
    }).write_parquet(roster / "player_game_lookup.parquet")
    result = load_possession_index(tmp_path)
    assert result.height == 2
    first, second = result.to_dicts()
    assert first["playername"] == "Home Player"
    assert first["shirt_number"] == 9
    assert first["opponent_team"] == "Away Team"
    assert second["playername"] is None
    assert second["opponent_team"] is None


@pytest.mark.parametrize("home_team", [True, False])
def test_colors_follow_team_and_identity(home_team: bool) -> None:
    """Behavior: orange follows roster identity on either team.

    Input: unsorted tracking frames, both teams wearing number 9, plus
    home teammate 4; the opponent is farther from the ball.
    Expected: only the selected team's number 9 is orange; other allies
    are blue and opponents red. Numeric frames are sorted and unique.
    Guards against: home/away color inversions and shirt-number collisions.
    """
    payload = possession_payload(
        _frames(), shirt_number=9, home_team=home_team, frame_rate=25,
    )
    assert [row["frame"] for row in payload["frames"]] == [10, 11, 12]
    players = payload["frames"][0]["players"]
    expected = (["#f97316", "#2563eb", "#dc2626"] if home_team else
                ["#dc2626", "#dc2626", "#f97316"])
    assert [player["color"] for player in players] == expected


def test_missing_and_hidden_positions_are_omitted() -> None:
    """Behavior: unavailable coordinates never enter browser JSON.

    Input: one frame with a NaN player, an estimated player, no away
    players, and a null-coordinate ball.
    Expected: with estimates hidden the player list is empty and ball
    is None; standalone HTML contains no NaN coordinates.
    Guards against: invalid canvas positions and invented highlights.
    """
    estimated = {**_player("9"), "visibility": "ESTIMATED"}
    frames = pl.DataFrame({
        "framenum": [1],
        "home_players_smooth": [[_player("4", float("nan")), estimated]],
        "away_players_smooth": [None],
        "balls_smooth": [{"x": None, "y": 1.0}],
    })
    payload = possession_payload(
        frames, shirt_number=9, home_team=True, frame_rate=25,
        show_estimated=False,
    )
    assert payload["frames"][0]["players"] == []
    assert payload["frames"][0]["ball"] is None
    html = visualize_player_possession(
        frames, shirt_number=9, home_team=True, frame_rate=25,
        show_estimated=False,
    )
    assert "__POSSESSION_DATA__" not in html
    assert '"ball": null' in html
    assert "NaN" not in html


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_playback_rate_is_rejected(fps: float) -> None:
    """Behavior: fail clearly when timing cannot be interpreted.

    Input: normal tracking DataFrame and a zero, negative or nonfinite FPS.
    Expected: ValueError instead of an invalid or endless browser timer.
    Guards against: division by zero and nonstandard JSON numeric values.
    """
    with pytest.raises(ValueError, match="frame_rate"):
        possession_payload(
            _frames(), shirt_number=9, home_team=True, frame_rate=fps,
        )


@pytest.mark.parametrize("tempo, expected", [
    (7.25, 7.25), (0.0, 0.0), (None, None),
    (float("nan"), None), (float("inf"), None), (-1.0, None),
])
def test_possession_tempo_in_export(
    tempo: float | None, expected: float | None,
) -> None:
    """Export a possession-level tempo without changing tracking frames.

    Input: normal tracking DataFrame plus a known tempo or unavailable,
    negative or nonfinite value.
    Expected: HTML embeds 7.25 or zero unchanged, invalid/missing values
    become JSON null; all three unique tracking frames remain present.
    Guards against: dropping summary metrics in export, reporting missing
    tempo as zero, or failing JSON serialization on missing measurements.
    """
    html = visualize_player_possession(
        _frames(), shirt_number=9, home_team=True, frame_rate=25,
        ball_speed_tempo=tempo,
    )
    encoded = html.split("const data = ", 1)[1].split(";\n", 1)[0]
    payload = json.loads(encoded)
    assert payload["ball_speed_tempo"] == expected
    assert [row["frame"] for row in payload["frames"]] == [10, 11, 12]
