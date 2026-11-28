"""Align source player arrays with production's normalized ball frame."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_list_like
import pyarrow.parquet as pq

PLAYER_COLUMNS = ("home_players_smooth", "away_players_smooth")
_NORMALIZED_ATTRIBUTE = "tempoctrl_player_overlays_normalized"


def _rotate_players(players: Any) -> Any:
    """Copy player records and rotate x/y without altering metadata."""
    if not is_list_like(players):
        return players
    rotated = []
    for player in players:
        if player is None:
            rotated.append(None)
            continue
        record = dict(player)
        for field in ("x", "y"):
            if record.get(field) is not None:
                record[field] = -record[field]
        rotated.append(record)
    return rotated


def align_player_overlays(frames: pd.DataFrame) -> pd.DataFrame:
    """Rotate both player teams to match already-normalized ball rows.

    Production stores normalized balls alongside source-oriented player
    arrays. For L possessions, negate player x/y only; keep the ball
    and all metadata unchanged. R and unknown directions need no flip,
    matching production's ball transformation. Files without direction
    retain their supplied coordinates, supporting source-view adapters.
    Never mutate input records. Mark aligned frames in Pandas attrs so
    applying this helper twice does not rotate the players again.
    """
    result = frames.copy()
    if (
        result.attrs.get(_NORMALIZED_ATTRIBUTE, False)
        or "attacking_team_direction" not in result.columns
    ):
        return result
    left = result["attacking_team_direction"].eq("L").fillna(False)
    for column in PLAYER_COLUMNS:
        if column in result.columns:
            result[column] = [
                _rotate_players(players) if rotate else players
                for players, rotate in zip(result[column], left)
            ]
    result.attrs[_NORMALIZED_ATTRIBUTE] = True
    return result


def read_plot_frames(
    data_path: str | Path,
    *,
    columns: Sequence[str],
    filters: Sequence[tuple[str, str, Any]],
) -> pd.DataFrame:
    """Read plotting columns and optional direction, then align players.

    The direction column is projected only when present in the file.
    Historical source-coordinate views without it remain unchanged.
    Read-only alignment changes the plotting view, never its Parquet
    source or the normalized ball coordinates used for tempo.
    """
    selected = list(columns)
    available = pq.ParquetDataset(data_path).schema.names
    if (
        "attacking_team_direction" in available
        and "attacking_team_direction" not in selected
    ):
        selected.append("attacking_team_direction")
    frames = pd.read_parquet(
        data_path, columns=selected, filters=list(filters),
    )
    return align_player_overlays(frames)
