"""Check configurable viewer paths using external synthetic datasets."""

from pathlib import Path
import runpy

import polars as pl
import pytest

APP_PATH = Path(__file__).resolve().parents[2] / "apps/possession_viewer.py"


def _write_dataset(data_dir: Path, game_id: int, name: str) -> None:
    """Write one spell and two tracking frames beneath a data directory.

    The summary and event each identify player 100 on team 10. Two roster
    rows map their shirt number and opponent. The integrated match has
    frames 10 and 11 with unchanged tracking positions. These inputs
    should join to one catalogue row and render one two-frame possession.
    """
    analysis = data_dir / "analysis"
    events = data_dir / "processed/gradient_sports/events"
    roster = data_dir / "curated/gradient_sports/metadata_lookup"
    tracking = data_dir / "integrated/gradient_sports"
    for directory in (analysis, events, roster, tracking):
        directory.mkdir(parents=True)
    possession_id = f"{game_id}_spell"
    pl.DataFrame({
        "game_id": [game_id],
        "match_team_player_possession_id": [possession_id],
        "start_frame": [10], "end_frame": [11], "frame_rate": [25.0],
        "ball_speed_tempo_player": [game_id + 0.25],
        "elapsed_frames": [1.0],
    }).write_parquet(analysis / "player_possessions.parquet")
    pl.DataFrame({
        "game_id": [game_id],
        "match_team_player_possession_id": [possession_id],
        "player_id": [100], "team_id": [10],
        "playername": [name], "teamname": ["Home"],
        "hometeam": [True], "formattedgameclock": ["00:01"],
    }).write_parquet(events / f"{game_id}.parquet")
    pl.DataFrame({
        "game_id": [game_id, game_id], "player_id": [100, 200],
        "team_id": [10, 20], "opponent_id": [20, 10],
        "team_name": ["Home", "Away"], "shirt_number": [9, 9],
    }).write_parquet(roster / "player_game_lookup.parquet")
    player = {"jerseyNum": "9", "x": 1.0, "y": 2.0,
              "visibility": "VISIBLE"}
    pl.DataFrame({
        "game_id": [game_id, game_id], "framenum": [10, 11],
        "match_team_possession_id": ["team", "team"],
        "match_team_player_possession_id": [possession_id] * 2,
        "successful_pass_or_cross": [False, False],
        "home_players_smooth": [[player], [player]],
        "away_players_smooth": [[player], [player]],
        "balls_smooth": [
            {"x": 1.0, "y": 2.0, "visibility": "VISIBLE"}
        ] * 2,
    }).write_parquet(tracking / f"{game_id}.parquet")


def test_external_directory_switch_updates_catalogue_and_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use two external datasets without relying on repository data.

    Input: one spell per data directory, different players and matches;
    launch from a third working directory. Use an absolute path first,
    then a relative path to the other dataset, including spaces.
    Expected: one possession, matching player and match on each render;
    two tracking frames, no errors, no stale catalogue from the first path.
    Guards against: hardcoded repo paths, incorrect path resolution and
    cache reuse across distinct data directories. Joins remain one-to-one.
    """
    testing = pytest.importorskip("streamlit.testing.v1")
    first = tmp_path / "first dataset"
    second = tmp_path / "second dataset"
    _write_dataset(first, 7, "First Player")
    _write_dataset(second, 8, "Second Player")
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    monkeypatch.chdir(launch_dir)
    app = testing.AppTest.from_file(str(APP_PATH))
    app.session_state["data_directory"] = str(first)
    app.run()
    assert not app.exception and not app.error
    assert app.sidebar.selectbox[0].options == ["First Player (Home)"]
    assert app.selectbox[0].options == [
        "Game 7 vs Away | 00:01 | frames 10–11 | "
        "Tempo 7.25 m/s | Measured duration 0.04 s"
    ]
    assert any("2 available frames" in item.value for item in app.caption)
    assert '"ball_speed_tempo": 7.25' in app.get("iframe")[0].proto.srcdoc
    app.sidebar.text_input[0].set_value("../second dataset").run()
    assert not app.exception and not app.error
    assert app.sidebar.selectbox[0].options == ["Second Player (Home)"]
    assert '"ball_speed_tempo": 8.25' in app.get("iframe")[0].proto.srcdoc
    assert app.selectbox[0].options == [
        "Game 8 vs Away | 00:01 | frames 10–11 | "
        "Tempo 8.25 m/s | Measured duration 0.04 s"
    ]


def test_invalid_or_blank_directory_is_reported(tmp_path: Path) -> None:
    """Explain invalid paths without falling back to repository data.

    Input: no DataFrames; select a missing directory, an existing empty
    directory, then a blank field.
    Expected: missing directory/files produce errors and no filters;
    a blank field produces guidance without an exception.
    Guards against: uncaught path failures and silent default fallback.
    """
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(APP_PATH))
    app.session_state["data_directory"] = str(tmp_path / "missing")
    app.run()
    assert not app.exception
    assert "Data directory does not exist" in app.error[0].value
    assert not app.selectbox
    app.sidebar.text_input[0].set_value(str(tmp_path)).run()
    assert not app.exception and app.error
    assert not app.selectbox
    app.sidebar.text_input[0].set_value("  ").run()
    assert not app.exception and not app.error
    assert app.info[0].value == "Enter a data directory to browse possessions."


@pytest.mark.parametrize("tempo, frames, fps, expected", [
    (7.256, 75.0, 25.0, "Tempo 7.26 m/s | Measured duration 3.00 s"),
    (None, None, 25.0, "Tempo unavailable | Measured duration unavailable"),
    (float("nan"), float("inf"), 25.0,
     "Tempo unavailable | Measured duration unavailable"),
    (0.0, 0.0, 25.0, "Tempo 0.00 m/s | Measured duration 0.00 s"),
    (7.25, 75.0, 0.0, "Tempo 7.25 m/s | Measured duration unavailable"),
])
def test_dropdown_uses_measured_duration(
    tempo: float | None, frames: float | None, fps: float, expected: str,
) -> None:
    """Distinguish measured duration from the full possession frame span.

    Input: a catalogue-row dictionary, not a DataFrame, with frames
    10–210. At 25 FPS the span is eight seconds, but 75 measured frames
    represent three seconds. Other cases cover missing, nonfinite or
    zero measurements and an invalid FPS.
    Expected: retain match/clock/frames, append rounded tempo and measured
    duration, and label unavailable metrics without dividing by zero.
    Guards against: substituting full span for the tempo denominator,
    showing missing measurements as zero and dropping existing labels.
    """
    label = runpy.run_path(str(APP_PATH))["_possession_label"]({
        "game_id": 7, "opponent_team": "Away",
        "formattedgameclock": "00:01", "start_frame": 10,
        "end_frame": 210, "frame_rate": fps, "elapsed_frames": frames,
        "ball_speed_tempo_player": tempo,
    })
    assert label == f"Game 7 vs Away | 00:01 | frames 10–210 | {expected}"
