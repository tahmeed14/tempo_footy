"""Browse player possessions with the optional Streamlit application.

Run from the repository root:
    uv run --extra viewer streamlit run \
        apps/possession_viewer.py
"""

import math
from pathlib import Path
from typing import Any

import polars as pl

from tempoctrl.gradient_sports.viewer_data import load_possession_frames
from tempoctrl.gradient_sports.viewer_data import load_possession_index
from tempoctrl.visualize.player_possession import visualize_player_possession

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _format_metric(value: float | None, unit: str) -> str:
    """Format a nonnegative finite measurement with its unit."""
    if value is None or not math.isfinite(value) or value < 0:
        return "unavailable"
    return f"{value:.2f} {unit}"


def _possession_label(row: dict[str, Any]) -> str:
    """Describe a possession with tempo and its measured duration."""
    elapsed_frames = row.get("elapsed_frames")
    frame_rate = row.get("frame_rate")
    duration = None
    if (elapsed_frames is not None and frame_rate is not None
            and math.isfinite(frame_rate) and frame_rate > 0):
        duration = elapsed_frames / frame_rate
    tempo_text = _format_metric(row.get("ball_speed_tempo_player"), "m/s")
    duration_text = _format_metric(duration, "s")
    return (
        f"Game {row['game_id']} vs {row['opponent_team']} | "
        f"{row['formattedgameclock'] or 'Clock unavailable'} | "
        f"frames {row['start_frame']}–{row['end_frame']} | "
        f"Tempo {tempo_text} | Measured duration {duration_text}"
    )


def main() -> None:
    """Filter the possession catalogue and display a single spell."""
    import streamlit as st

    st.set_page_config(page_title="Player possessions", layout="wide")
    st.title("Player possession viewer")
    st.caption(
        "Choose a player and opponent, then inspect each possession. "
        "Orange: selected player · Blue: teammates · Red: opponents."
    )
    directory = st.sidebar.text_input(
        "Data directory", value=str(DEFAULT_DATA_DIR), key="data_directory",
        help=(
            "Folder containing analysis/, processed/, curated/ and "
            "integrated/. Relative paths use the working directory "
            "where Streamlit was launched; ~ expands to your home folder."
        ),
    )
    if st.sidebar.button("Refresh data"):
        st.cache_data.clear()

    cached_index = st.cache_data(ttl=300)(load_possession_index)
    cached_frames = st.cache_data(ttl=300, max_entries=8)(
        load_possession_frames
    )
    try:
        if not directory.strip():
            st.info("Enter a data directory to browse possessions.")
            return
        data_dir = Path(directory.strip()).expanduser().resolve()
        if not data_dir.is_dir():
            raise FileNotFoundError(
                f"Data directory does not exist: {data_dir}"
            )
        index = cached_index(data_dir)
        available = {
            int(p.stem) for p in (
                data_dir / "integrated/gradient_sports"
            ).glob("*.parquet") if p.stem.isdigit()
        }
        index = index.filter(pl.col("game_id").is_in(available))
        missing = index.filter(
            pl.any_horizontal(
                pl.col(name).is_null() for name in (
                    "player_id", "playername", "shirt_number",
                    "hometeam", "opponent_team", "frame_rate",
                )
            )
        ).height
        if missing:
            st.warning(f"{missing} spells lack required identity metadata.")
        index = index.drop_nulls(
            ["player_id", "playername", "shirt_number", "hometeam",
             "opponent_team", "frame_rate"]
        )
        if index.is_empty():
            st.info("No possessions with matching local tracking data.")
            return
        players = index.select(
            "player_id", "playername", "teamname"
        ).unique().sort("playername")
        player_options = {
            row["player_id"]: f"{row['playername']} ({row['teamname']})"
            for row in players.iter_rows(named=True)
        }
        player_id = st.sidebar.selectbox(
            "Player Name", list(player_options),
            format_func=player_options.get,
        )
        selected = index.filter(pl.col("player_id") == player_id)
        opponents = selected["opponent_team"].unique().sort().to_list()
        opponent = st.sidebar.selectbox(
            "Opponent Team", ["All opponents", *opponents]
        )
        if opponent != "All opponents":
            selected = selected.filter(pl.col("opponent_team") == opponent)
        rows = selected.to_dicts()
        labels = [_possession_label(row) for row in rows]
        choice = st.selectbox(
            f"Possession ({len(rows)} available)", range(len(rows)),
            format_func=lambda value: labels[value],
        )
        row = rows[choice]
        show_estimated = st.sidebar.checkbox(
            "Include estimated positions", value=True
        )
        with st.spinner("Loading possession tracking…"):
            frames = cached_frames(
                data_dir / "integrated/gradient_sports"
                / f"{row['game_id']}.parquet",
                row["match_team_player_possession_id"],
            )
        st.caption(
            f"{row['match_team_player_possession_id']} · "
            f"{frames.height} available frames · "
            f"{row['frame_rate']:.2f} frames/second"
        )
        html = visualize_player_possession(
            frames, shirt_number=row["shirt_number"],
            home_team=row["hometeam"], frame_rate=row["frame_rate"],
            show_estimated=show_estimated,
            ball_speed_tempo=row.get("ball_speed_tempo_player"),
        )
        st.iframe(html, height=850, alt="Player possession playback")
        st.download_button(
            "Download interactive possession", data=html,
            file_name=f"possession_{row['game_id']}_{choice}.html",
            mime="text/html",
        )
        st.caption(
            "Orange follows the selected player's attributed possession, "
            "including pass flight and the shared reception endpoint. "
            "Missing tracking positions are omitted."
        )
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        st.error(f"Could not load possession data: {error}")
        st.info("See apps/README.md for required pipeline outputs.")


if __name__ == "__main__":
    main()
