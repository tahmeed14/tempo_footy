"""Preserve disallowed actions and mark their tracking boundaries."""

import polars as pl

EVENT_FLAG_COLUMNS = ("initialnonevent", "nonevent")
DISALLOWED_COLUMN = "is_disallowed"
ELIGIBILITY_SEGMENT_COLUMN = "possession_eligibility_segment"
TRACKING_ELIGIBILITY_COLUMNS = (
    *EVENT_FLAG_COLUMNS,
    "is_disallowed_possession",
    "is_disallowed_action",
    DISALLOWED_COLUMN,
)


def disallowed_event_expression(df: pl.DataFrame) -> pl.Expr:
    """Identify disallowed unfinalized event rows with known flags."""
    flags = [
        pl.col(column).fill_null(False)
        for column in ("ge_initialnonevent", "pe_nonevent")
        if column in df.columns
    ]
    return pl.any_horizontal(flags or [pl.lit(False)])


def attach_tracking_eligibility(
    tracking: pl.LazyFrame,
    events: pl.LazyFrame,
) -> pl.LazyFrame:
    """Flag disallowed tracking without relaxing the metadata join.

    Resolve parent-possession flags by game-event ID and action flags
    by possession-event ID independently. This also detects disallowed
    actions whose tracking parent ID disagrees with the events table.
    Null action IDs never match. Unknown flags do not imply exclusion.

    A disallowed initial touch excludes its entire production player
    possession, including other parent events sharing that ID. Exclude
    its inclusive tracking intervals, including unannotated frames.
    An individually
    disallowed action marks its annotated frame; downstream inference
    resets there rather than using it as an observation or pass anchor.
    All copies of an excluded physical frame share the exclusion.
    Source IDs, coordinates, and exact-join flag values are preserved.
    """
    parent_keys = ("game_id", "game_event_id")
    action_keys = ("game_id", "possession_event_id")
    player_possession = "match_team_player_possession_id"
    if player_possession in events.collect_schema():
        events = events.with_columns(
            (
                pl.col("initialnonevent").fill_null(False).any()
                .over("game_id", player_possession)
                & pl.col(player_possession).is_not_null()
            ).alias("__disallowed_player_possession"),
        )
    else:
        events = events.with_columns(
            pl.lit(False).alias("__disallowed_player_possession")
        )
    parents = events.drop_nulls(parent_keys).group_by(parent_keys).agg(
        (
            pl.col("initialnonevent").fill_null(False)
            | pl.col("__disallowed_player_possession")
        ).any()
        .alias("__parent_disallowed"),
    )
    actions = events.drop_nulls(action_keys).group_by(action_keys).agg(
        (
            pl.col("initialnonevent").fill_null(False)
            | pl.col("__disallowed_player_possession")
        ).any()
        .alias("__action_parent_disallowed"),
        pl.col("nonevent").fill_null(False).any()
        .alias("is_disallowed_action"),
    )
    flagged = (
        tracking.join(
            parents, on=parent_keys, how="left", validate="m:1",
            maintain_order="left",
        )
        .join(
            actions, on=action_keys, how="left", validate="m:1",
            maintain_order="left",
        )
        .with_columns(
            (
                pl.col("__parent_disallowed").fill_null(False)
                | pl.col("__action_parent_disallowed").fill_null(False)
            ).alias("is_disallowed_possession"),
            pl.col("is_disallowed_action").fill_null(False),
        )
        .drop("__parent_disallowed", "__action_parent_disallowed")
    )
    schema = flagged.collect_schema()
    game_event = schema.get("game_event")
    frame_keys = ("game_id", "framenum")
    if isinstance(game_event, pl.Struct) and {
        "start_frame", "end_frame",
    } <= game_event.to_schema().keys():
        intervals = (
            flagged.filter(pl.col("is_disallowed_possession"))
            .select(
                "game_id",
                pl.col("game_event").struct.field("start_frame")
                .alias("__start"),
                pl.col("game_event").struct.field("end_frame")
                .alias("__end"),
            )
            .drop_nulls().unique()
            .filter(pl.col("__end") >= pl.col("__start"))
            .select(
                "game_id",
                pl.int_ranges("__start", pl.col("__end") + 1)
                .alias("framenum"),
            )
            .explode("framenum").unique()
            .with_columns(pl.lit(True).alias("__disallowed_interval"))
        )
        flagged = flagged.join(
            intervals, on=frame_keys, how="left", validate="m:1",
            maintain_order="left",
        ).with_columns(
            (
                pl.col("is_disallowed_possession")
                | pl.col("__disallowed_interval").fill_null(False)
            ).alias("is_disallowed_possession"),
        ).drop("__disallowed_interval")
    disallowed = (
        pl.col("is_disallowed_possession") | pl.col("is_disallowed_action")
    )
    if "framenum" in schema:
        disallowed = disallowed.any().over(frame_keys)
    return flagged.with_columns(disallowed.alias(DISALLOWED_COLUMN))
