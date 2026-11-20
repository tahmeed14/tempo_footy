"""Load Gradient Sports data for the player possession viewer."""

from pathlib import Path

import polars as pl

from tempoctrl.gradient_sports.possessions_transform import (
    POSSESSION_COLUMNS,
    create_synthetic_final_pass_frame,
    fill_bounded_possessions_id,
    propagate_successful_delivery_possession,
)

POSSESSION_ID = "match_team_player_possession_id"


def load_possession_index(data_dir: str | Path) -> pl.DataFrame:
    """Join all player spells to event identities and opponent names.

    Use the unfiltered possession summary rather than the model cohort.
    Joins validate cardinality and retain unmatched summaries explicitly.
    ``data_dir`` contains analysis/, processed/, curated/ and integrated/;
    it need not be inside a repository checkout. Expand ``~`` in paths.
    """
    data_dir = Path(data_dir).expanduser()
    summaries = pl.read_parquet(
        data_dir / "analysis/player_possessions.parquet"
    )
    events = (
        pl.scan_parquet(
            data_dir / "processed/gradient_sports/events/*.parquet"
        )
        .filter(pl.col(POSSESSION_ID).is_not_null())
        .group_by("game_id", POSSESSION_ID)
        .agg(
            pl.col("player_id").drop_nulls().first(),
            pl.col("team_id").drop_nulls().first(),
            pl.col("playername").drop_nulls().first(),
            pl.col("teamname").drop_nulls().first(),
            pl.col("hometeam").drop_nulls().first(),
            pl.col("formattedgameclock").drop_nulls().first(),
        )
        .collect()
        .with_columns(pl.col("game_id").cast(summaries.schema["game_id"]))
    )
    roster = pl.read_parquet(
        data_dir / "curated/gradient_sports/metadata_lookup/"
        "player_game_lookup.parquet"
    ).with_columns(pl.col("game_id").cast(summaries.schema["game_id"]))
    teams = roster.select(
        "game_id", pl.col("team_id").alias("opponent_id"),
        pl.col("team_name").alias("opponent_team"),
    ).unique()
    return (
        summaries.join(events, on=["game_id", POSSESSION_ID],
                       how="left", validate="1:1")
        .join(
            roster.select("game_id", "player_id", "team_id",
                          "shirt_number", "opponent_id"),
            on=["game_id", "player_id", "team_id"],
            how="left", validate="m:1",
        )
        .join(teams, on=["game_id", "opponent_id"],
              how="left", validate="m:1")
        .sort("game_id", "start_frame", POSSESSION_ID)
    )


def load_possession_frames(
    match_path: str | Path, possession_id: str,
) -> pl.DataFrame:
    """Reconstruct a spell, including its shared pass endpoint.

    Apply production attribution before filtering to keep gap boundaries.
    Preserve provider coordinates for both players and ball: the analysis
    transform rotates only the ball and cannot be used for this overlay.
    Duplicate event rows collapse to one tracking state per frame.
    """
    frames = pl.scan_parquet(match_path)
    frames = fill_bounded_possessions_id(frames, POSSESSION_COLUMNS)
    frames = propagate_successful_delivery_possession(frames)
    frames = create_synthetic_final_pass_frame(frames)
    result = (
        frames.filter(pl.col(f"dev_{POSSESSION_ID}") == possession_id)
        .select("game_id", "framenum", "home_players_smooth",
                "away_players_smooth", "balls_smooth",
                "is_synthetic_pass_end")
        .unique(subset=["game_id", "framenum"], maintain_order=True)
        .sort("framenum")
        .collect()
    )
    if result.is_empty():
        raise ValueError(f"No tracking frames for {possession_id!r}.")
    return result


