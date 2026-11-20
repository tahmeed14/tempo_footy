"""Render prepared player possession frames as interactive HTML."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import polars as pl


def _valid_position(record: dict[str, Any]) -> bool:
    """Return whether a tracking record has finite planar coordinates."""
    return all(
        isinstance(record.get(axis), (int, float))
        and math.isfinite(record[axis]) for axis in ("x", "y")
    )


def possession_payload(
    frames: pl.DataFrame, *, shirt_number: int, home_team: bool,
    frame_rate: float, show_estimated: bool = True,
    ball_speed_tempo: float | None = None,
) -> dict[str, Any]:
    """Prepare ordered browser frames with team-relative player colors.

    Highlight the roster identity, never the nearest player to the ball.
    Missing players remain missing; a status flag makes this visible.
    """
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frame_rate must be finite and positive.")
    if frames.is_empty():
        raise ValueError("At least one tracking frame is required.")
    rows = []
    for row in frames.sort("framenum").unique(
        subset=["framenum"], maintain_order=True,
    ).iter_rows(named=True):
        players = []
        for side in ("home", "away"):
            teammate = (side == "home") == home_team
            for player in row[f"{side}_players_smooth"] or []:
                if not _valid_position(player):
                    continue
                if not show_estimated and player["visibility"] != "VISIBLE":
                    continue
                selected = teammate and (
                    str(player.get("jerseyNum")) == str(shirt_number)
                )
                color = "#f97316" if selected else (
                    "#2563eb" if teammate else "#dc2626"
                )
                players.append({
                    "x": player["x"], "y": player["y"],
                    "label": player.get("jerseyNum", ""),
                    "color": color, "selected": selected,
                })
        ball = row["balls_smooth"]
        if ball and (not _valid_position(ball) or (
            not show_estimated and ball.get("visibility") != "VISIBLE"
        )):
            ball = None
        rows.append({
            "frame": row["framenum"], "players": players,
            "ball": {k: ball[k] for k in ("x", "y")} if ball else None,
            "endpoint": bool(row.get("is_synthetic_pass_end")),
        })
    tempo = ball_speed_tempo
    if tempo is not None and (not math.isfinite(tempo) or tempo < 0):
        tempo = None
    return {"fps": frame_rate, "frames": rows, "ball_speed_tempo": tempo}


def visualize_player_possession(
    frames: pl.DataFrame, *, shirt_number: int, home_team: bool,
    frame_rate: float, show_estimated: bool = True,
    ball_speed_tempo: float | None = None,
) -> str:
    """Return standalone HTML with play, pause, step, and scrub controls.

    Render with IPython.display.HTML, save as an .html file, or embed in
    Streamlit. Every observed frame is retained. Frame gaps affect playback
    timing; no positions are invented between observations. The selected
    player stays orange throughout the attributed spell, even in flight.
    ``ball_speed_tempo`` is the whole-possession metric in m/s, shown
    beside the frame status. Missing or invalid values show unavailable.
    """
    payload = possession_payload(
        frames, shirt_number=shirt_number, home_team=home_team,
        frame_rate=frame_rate, show_estimated=show_estimated,
        ball_speed_tempo=ball_speed_tempo,
    )
    template = Path(__file__).with_name("player_possession.html").read_text()
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__POSSESSION_DATA__", data)
