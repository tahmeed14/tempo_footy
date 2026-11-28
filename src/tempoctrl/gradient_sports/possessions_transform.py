"""Transform Gradient Sports possession data."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from tempoctrl.gradient_sports.ball_coordinates import (
    BALL_RECONCILIATION_COLUMNS,
    DEFAULT_BALL_RECONCILIATION_TOLERANCE_M,
    reconcile_ball_coordinates,
)
from tempoctrl.gradient_sports.ball_metrics import add_ball_metrics
from tempoctrl.gradient_sports.event_eligibility import (
    DISALLOWED_COLUMN,
    ELIGIBILITY_SEGMENT_COLUMN,
    TRACKING_ELIGIBILITY_COLUMNS,
)
from tempoctrl.gradient_sports.frame_rates import FrameRateSpec
from tempoctrl.gradient_sports.ingest import scan_processed_files
from tempoctrl.gradient_sports.interpolations import (
    interpolate_ball_coordinates,
)

POSSESSION_COLUMNS = (
    "match_team_possession_id",
    "match_team_player_possession_id",
)

TRACKING_COLUMNS = (
    "balls_smooth",
    "away_players_smooth",
    "home_players_smooth",
)

REQUIRED_COLUMNS = (
    "game_id",
    "period",
    "framenum",
    *POSSESSION_COLUMNS,
    *TRACKING_COLUMNS,
    "successful_pass_or_cross",
)

# FIXME: should we add period?
SORT_COLUMNS = (
    "game_id",
    "framenum",
)

ATTACKING_DIRECTION_COLUMNS = (
    "match_team_possession_id",
    "attacking_team_direction",
)

_CURRENT_POSSESSION_COLUMN = "__current_player_possession_id"
_SUCCESSFUL_DELIVERY_COLUMN = "__successful_delivery_possession_id"
_POSSESSION_SEGMENT_COLUMN = "__possession_segment"
_CURRENT_TEAM_POSSESSION_COLUMN = "__current_team_possession_id"
_TEAM_BOUNDARY_COLUMN = "__team_possession_boundary"
_TEAM_SEGMENT_COLUMN = "__team_possession_segment"
POSSESSION_CONFLICT_COLUMN = "has_possession_conflict"
SYNTHETIC_PASS_END_COLUMN = "is_synthetic_pass_end"

PITCH_LENGTH_METERS = 105.0
PITCH_HALF_LENGTH_METERS = PITCH_LENGTH_METERS / 2
PITCH_THIRD_BOUNDARY_METERS = PITCH_LENGTH_METERS / 6
PITCH_THIRD_DTYPE = pl.Enum(["Defensive", "Middle", "Attacking"])


def _inference_boundary(df: pl.LazyFrame) -> pl.Expr:
    """Reset possession inference at conflicts or disallowed frames."""
    schema = df.collect_schema()
    return pl.any_horizontal(
        pl.col(column).fill_null(False)
        for column in (POSSESSION_CONFLICT_COLUMN, DISALLOWED_COLUMN)
        if column in schema
    )


def validate_possession_columns(df_in: pl.LazyFrame) -> pl.LazyFrame:
    """Require the columns used by possession propagation.

    Schema validation reads only Parquet metadata and does not collect
    the tracking rows.
    """
    schema = df_in.collect_schema()
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in schema
    ]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Missing possession columns: {missing}")

    return df_in


def _overlapping_initial_touch_end_frames(
    df_in: pl.LazyFrame,
) -> pl.LazyFrame | None:
    """Find repeated touch markers immediately after another team's pass.

    Require both annotated boundaries of a game event whose key is
    absent from the intervening frames, and a completed delivery by a
    different team possession on the frame before the end. Inputs
    without frame-boundary metadata retain their possession evidence.
    """
    schema = df_in.collect_schema()
    game_event = schema.get("game_event")
    if not isinstance(game_event, pl.Struct):
        return None
    if not {"start_frame", "end_frame"} <= game_event.to_schema().keys():
        return None
    if not {
        "game_event_id", "possession_event_id", "possession_event_type",
    } <= schema.keys():
        return None

    frame = pl.col("framenum")
    start = pl.col("game_event").struct.field("start_frame")
    end = pl.col("game_event").struct.field("end_frame")
    initial_touch = (
        pl.col("possession_event_id").is_null()
        & (pl.col("possession_event_type") == "IT")
        & (end - start > 1)
    )
    team = pl.col(POSSESSION_COLUMNS[0])
    player = pl.col(POSSESSION_COLUMNS[1])
    deliveries = (
        df_in.filter(team.is_not_null() | player.is_not_null())
        .group_by(SORT_COLUMNS)
        .agg(
            team.drop_nulls().unique().alias("__delivery_teams"),
            player.drop_nulls().n_unique().alias("__delivery_player_count"),
            (
                pl.col("successful_pass_or_cross")
                & team.is_not_null()
                & player.is_not_null()
            ).any().alias("__completed_delivery"),
        )
        .filter(
            pl.col("__completed_delivery")
            & (pl.col("__delivery_teams").list.len() == 1)
            & (pl.col("__delivery_player_count") == 1)
        )
        .select(
            "game_id",
            (frame + 1).alias("framenum"),
            pl.col("__delivery_teams").list.first().alias("__delivery_team"),
        )
    )
    end_frames = (
        df_in.filter(pl.col("game_event_id").is_not_null())
        .group_by("game_id", "game_event_id")
        .agg(
            frame.n_unique().alias("__frame_count"),
            frame.filter(initial_touch & (frame == start))
            .first().alias("__start_frame"),
            frame.filter(initial_touch & (frame == end))
            .first().alias("framenum"),
            team.filter(initial_touch & (frame == end))
            .first().alias("__touch_team"),
        )
        .filter(
            (pl.col("__frame_count") == 2)
            & (pl.col("__start_frame") < frame)
        )
    )
    return (
        end_frames.join(deliveries, on=SORT_COLUMNS, how="inner")
        .filter(pl.col("__touch_team") != pl.col("__delivery_team"))
        .select("game_id", "game_event_id", "framenum")
    )


def _bounded_possession_id(
    poss_col: str,
    *,
    partition_columns: Sequence[str] = ("game_id",),
) -> pl.Expr:
    """Fill matching bounds within each game and optional segment."""
    possession_id = pl.col(poss_col)
    previous_id = possession_id.forward_fill().over(partition_columns)
    next_id = possession_id.backward_fill().over(partition_columns)
    return (
        pl.when(previous_id == next_id)
        .then(previous_id)
        .otherwise(possession_id)
        .alias(f"dev_{poss_col}")
    )


def fill_bounded_possessions_id(
    df: pl.LazyFrame,
    poss_col: str | Sequence[str],
) -> pl.LazyFrame:
    """Fill bounded null IDs in one or more possession columns.

    Leading nulls, trailing nulls, and gaps bounded by different IDs are
    left unchanged. The source column is preserved and the filled values
    are written to columns prefixed with ``dev_``. Multiple columns are
    accepted so callers can sort the input only once. Duplicate rows for
    a frame share their single non-null possession annotation.

    If any requested column has conflicting non-null IDs at a frame,
    mark all its rows with ``has_possession_conflict``. Preserve each
    existing ID, leave missing IDs unassigned, and prevent fills across
    that frame. Team and player conflicts share this boundary so missing
    IDs cannot be combined into an unsupported team/player pair.
    """
    possession_columns = (poss_col,) if isinstance(poss_col, str) else poss_col
    frame_columns = {
        column: f"__frame_{column}" for column in possession_columns
    }
    df = df.sort(SORT_COLUMNS, maintain_order=True).with_columns(
        pl.any_horizontal(
            pl.col(column).drop_nulls().n_unique().over(SORT_COLUMNS) > 1
            for column in possession_columns
        ).alias(POSSESSION_CONFLICT_COLUMN)
    )
    boundary = _inference_boundary(df)
    disallowed = (
        pl.col(DISALLOWED_COLUMN).fill_null(False)
        if DISALLOWED_COLUMN in df.collect_schema() else pl.lit(False)
    )
    return (
        df.with_columns(
            boundary.cast(pl.UInt32).cum_sum().over("game_id")
            .alias(_POSSESSION_SEGMENT_COLUMN),
            *(
                pl.when(~boundary)
                .then(pl.col(column).drop_nulls().first().over(SORT_COLUMNS))
                .alias(frame_column)
                for column, frame_column in frame_columns.items()
            ),
        )
        .with_columns(
            *(
                pl.when(~disallowed).then(pl.coalesce(
                    pl.col(column),
                    pl.when(~boundary).then(
                        _bounded_possession_id(
                            frame_column,
                            partition_columns=(
                                "game_id", _POSSESSION_SEGMENT_COLUMN,
                            ),
                        ),
                    ),
                )).alias(f"dev_{column}")
                for column, frame_column in frame_columns.items()
            )
        )
        .drop(*frame_columns.values(), _POSSESSION_SEGMENT_COLUMN)
    )


def _successful_delivery_id(
    poss_col: str,
    *,
    partition_columns: Sequence[str] = ("game_id",),
) -> pl.Expr:
    """Track the latest successful delivery within a game or segment."""
    possession_id = pl.col(poss_col)
    return (
        pl.when(
            possession_id.is_not_null()
            & pl.col("successful_pass_or_cross").fill_null(False)
        )
        .then(possession_id)
        .forward_fill()
        .over(partition_columns)
        .alias(_SUCCESSFUL_DELIVERY_COLUMN)
    )


def propagate_successful_delivery_possession(
    df_in: pl.LazyFrame,
) -> pl.LazyFrame:
    """Propagate a successful delivery until another possession starts.

    Existing bounded-gap fills are retained. An unbounded null receives
    the successful player's possession ID only while that ID remains the
    latest observed player possession in the game.
    When conflict flags are present, conflicting frames cannot seed or
    receive propagation and reset the delivery history for later rows.
    A change between known team possession IDs also resets that history.
    Missing team IDs alone do not stop an active delivery. Use derived
    team IDs when available, otherwise source team IDs; callers without
    either retain player-only propagation. Input must be frame ordered.
    """
    possession_column = "match_team_player_possession_id"
    development_column = f"dev_{possession_column}"
    possession_id = pl.col(possession_column)
    partition_columns = ("game_id",)
    temporary_columns = [
        _CURRENT_POSSESSION_COLUMN, _SUCCESSFUL_DELIVERY_COLUMN,
    ]
    schema = df_in.collect_schema()
    if any(column in schema for column in (
        POSSESSION_CONFLICT_COLUMN, DISALLOWED_COLUMN,
    )):
        df_in = df_in.with_columns(
            _inference_boundary(df_in)
            .cast(pl.UInt32)
            .cum_sum()
            .over("game_id")
            .alias(_POSSESSION_SEGMENT_COLUMN)
        )
        possession_id = pl.when(~_inference_boundary(df_in)).then(
            possession_id
        )
        partition_columns = ("game_id", _POSSESSION_SEGMENT_COLUMN)
        temporary_columns.append(_POSSESSION_SEGMENT_COLUMN)
    team_column = next(
        (
            column for column in (
                "dev_match_team_possession_id", "match_team_possession_id",
            ) if column in schema
        ),
        None,
    )
    if team_column is not None:
        current_team = pl.col(_CURRENT_TEAM_POSSESSION_COLUMN)
        previous_team = current_team.shift(1).over(partition_columns)
        df_in = (
            df_in.with_columns(
                pl.col(team_column).forward_fill().over(partition_columns)
                .alias(_CURRENT_TEAM_POSSESSION_COLUMN)
            )
            .with_columns(
                (previous_team.is_not_null() & (current_team != previous_team))
                .fill_null(False).alias(_TEAM_BOUNDARY_COLUMN)
            )
            .with_columns(
                pl.col(_TEAM_BOUNDARY_COLUMN).cast(pl.UInt32).cum_sum()
                .over(partition_columns).alias(_TEAM_SEGMENT_COLUMN)
            )
        )
        partition_columns = (*partition_columns, _TEAM_SEGMENT_COLUMN)
        temporary_columns.extend((
            _CURRENT_TEAM_POSSESSION_COLUMN, _TEAM_BOUNDARY_COLUMN,
            _TEAM_SEGMENT_COLUMN,
        ))
    df_in = df_in.with_columns(
        possession_id.alias(_CURRENT_POSSESSION_COLUMN)
    )
    delivery_is_active = pl.col(_CURRENT_POSSESSION_COLUMN) == pl.col(
        _SUCCESSFUL_DELIVERY_COLUMN
    )
    propagated_id = pl.when(delivery_is_active).then(
        pl.col(_SUCCESSFUL_DELIVERY_COLUMN)
    )

    return (
        df_in.with_columns(
            pl.col(_CURRENT_POSSESSION_COLUMN).forward_fill()
            .over(partition_columns)
            .alias(_CURRENT_POSSESSION_COLUMN),
            _successful_delivery_id(
                _CURRENT_POSSESSION_COLUMN,
                partition_columns=partition_columns,
            ),
        )
        .with_columns(
            pl.coalesce(
                pl.col(development_column),
                propagated_id,
            ).alias(development_column)
        )
        .drop(*temporary_columns)
    )


def create_synthetic_final_pass_frame(
    df_in: pl.LazyFrame,
) -> pl.LazyFrame:
    """Add a passer row at each successful delivery's receiver frame.

    The synthetic row carries the passer's derived possession IDs and
    the receiver frame's tracking state. All other source fields are
    null. Exactly one row is created per delivery boundary, even when a
    frame has duplicate source rows. Skip boundaries between different
    known team possessions. Flagged conflict frames reset the delivery
    history and cannot receive a synthetic endpoint.
    """
    schema = df_in.collect_schema()
    development_team = "dev_match_team_possession_id"
    development_player = "dev_match_team_player_possession_id"
    required_columns = (
        "game_id",
        "framenum",
        "match_team_player_possession_id",
        development_team,
        development_player,
        "successful_pass_or_cross",
        *TRACKING_COLUMNS,
    )
    missing_columns = [
        column for column in required_columns if column not in schema
    ]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Missing synthetic pass columns: {missing}")

    receiver_player = "__receiver_player_possession_id"
    frame_player = "__frame_player_possession_id"
    frame_team = "__frame_team_possession_id"
    successful_player = "__successful_player_possession_id"
    previous_player = "__previous_player_possession_id"
    previous_team = "__previous_team_possession_id"
    previous_success = "__previous_successful_player_possession_id"
    has_conflict_flags = POSSESSION_CONFLICT_COLUMN in schema
    boundary_columns = [
        column for column in (
            POSSESSION_CONFLICT_COLUMN, DISALLOWED_COLUMN,
        ) if column in schema
    ]

    frame_state = (
        df_in.group_by(SORT_COLUMNS)
        .agg(
            *(pl.col(column).any() for column in boundary_columns),
            pl.col("match_team_player_possession_id")
            .drop_nulls()
            .first()
            .alias(receiver_player),
            pl.col(development_player)
            .drop_nulls()
            .first()
            .alias(frame_player),
            pl.col(development_team).drop_nulls().first().alias(frame_team),
            pl.col("match_team_player_possession_id")
            .filter(pl.col("successful_pass_or_cross").fill_null(False))
            .drop_nulls()
            .first()
            .alias(successful_player),
            *(
                pl.col(column).drop_nulls().first().alias(column)
                for column in TRACKING_COLUMNS
            ),
            *(
                pl.col(column).first()
                for column in (
                    "period", ELIGIBILITY_SEGMENT_COLUMN,
                    *BALL_RECONCILIATION_COLUMNS,
                )
                if column in schema
            ),
        )
    )
    partition_columns = ("game_id",)
    if boundary_columns:
        frame_state = frame_state.sort(SORT_COLUMNS).with_columns(
            _inference_boundary(df_in)
            .cast(pl.UInt32)
            .cum_sum()
            .over("game_id")
            .alias(_POSSESSION_SEGMENT_COLUMN),
            *(
                pl.when(~_inference_boundary(df_in))
                .then(pl.col(column)).alias(column)
                for column in (
                    receiver_player, frame_player, frame_team,
                    successful_player,
                )
            ),
        )
        partition_columns = ("game_id", _POSSESSION_SEGMENT_COLUMN)
    frame_state = frame_state.with_columns(
        pl.col(frame_player)
        .shift(1)
        .over(partition_columns, order_by="framenum")
        .alias(previous_player),
        pl.col(frame_team)
        .shift(1)
        .over(partition_columns, order_by="framenum")
        .alias(previous_team),
        pl.col(successful_player)
        .forward_fill()
        .shift(1)
        .over(partition_columns, order_by="framenum")
        .alias(previous_success),
    )
    delivery_boundaries = frame_state.filter(
        pl.col(receiver_player).is_not_null()
        & pl.col(previous_player).is_not_null()
        & (pl.col(receiver_player) != pl.col(previous_player))
        & (pl.col(previous_success) == pl.col(previous_player))
        & (pl.col(frame_team) == pl.col(previous_team)).fill_null(True)
    )

    synthetic_values = {
        "game_id": pl.col("game_id"),
        "framenum": pl.col("framenum"),
        development_team: pl.col(previous_team),
        development_player: pl.col(previous_player),
        **{column: pl.col(column) for column in TRACKING_COLUMNS},
        **{
            column: pl.col(column)
            for column in (
                "period", ELIGIBILITY_SEGMENT_COLUMN,
                *BALL_RECONCILIATION_COLUMNS,
            )
            if column in schema
        },
    }
    if has_conflict_flags:
        synthetic_values[POSSESSION_CONFLICT_COLUMN] = pl.lit(False)
    for column in TRACKING_ELIGIBILITY_COLUMNS[2:]:
        if column in schema:
            synthetic_values[column] = pl.lit(False)
    source_schema = {
        column: dtype
        for column, dtype in schema.items()
        if column != SYNTHETIC_PASS_END_COLUMN
    }
    synthetic_rows = delivery_boundaries.select(
        *(
            synthetic_values.get(
                column,
                pl.lit(None, dtype=dtype),
            )
            .cast(dtype)
            .alias(column)
            for column, dtype in source_schema.items()
        ),
        pl.lit(True).alias(SYNTHETIC_PASS_END_COLUMN),
    )
    original_rows = df_in.select(*source_schema).with_columns(
        pl.lit(False).alias(SYNTHETIC_PASS_END_COLUMN)
    )

    return pl.concat(
        [original_rows, synthetic_rows],
        how="vertical",
    ).sort(
        [*SORT_COLUMNS, SYNTHETIC_PASS_END_COLUMN],
        descending=[False, False, True],
    )


def append_attacking_direction(df_in: pl.LazyFrame) -> pl.LazyFrame:
    """Append each possession's attacking direction."""
    path_events = Path("data/processed/gradient_sports/events/")
    df_events = scan_processed_files(
        path_events, columns=ATTACKING_DIRECTION_COLUMNS
    )

    return df_in.join(
        df_events.drop_nulls().unique(),
        left_on="dev_match_team_possession_id",
        right_on="match_team_possession_id",
        how="left",
        maintain_order="left",
        suffix="_event",
        coalesce=True,
        validate="m:1",
    )


def _flip_if_attacking_left(struct_name: str, struct_column: str) -> pl.Expr:
    """Reflect coordinates when the team is attacking left.

    This makes all downstream coordinates run from left to right.
    """
    value = pl.col(struct_name).struct.field(struct_column)

    return (
        pl.when(pl.col("attacking_team_direction") == "L")
        .then(-value)
        .otherwise(value)
        .alias(struct_column)
    )


def normalize_ball_coordinates(df_in: pl.LazyFrame) -> pl.LazyFrame:
    """Normalize x/y while preserving every other ball struct field.

    Preserve field order, metadata, and existing null-field behavior.
    In particular, retain interpolation markers so normalization cannot
    bypass the interpolation helper's protection against accidental use
    of previously imputed coordinates as observations.
    """
    ball_fields = df_in.collect_schema()["balls_smooth"].fields
    return df_in.with_columns(
        pl.struct(
            _flip_if_attacking_left("balls_smooth", field.name)
            if field.name in ("x", "y")
            else pl.col("balls_smooth").struct.field(field.name)
            for field in ball_fields
        ).alias("balls_smooth")
    )


def label_pitch_thirds(df_in: pl.LazyFrame) -> pl.LazyFrame:
    """Label valid, normalized ball x coordinates by pitch third.

    Coordinates must use a centered 105-meter pitch and be normalized so
    the possessing team attacks from left to right. Boundary coordinates
    belong to the third immediately to their left: ``-17.5`` is
    defensive and ``17.5`` is middle. Missing, non-finite, and
    out-of-pitch values remain unlabeled.
    """
    coord_x = pl.col("balls_smooth").struct.field("x")

    valid_coordinate = coord_x.is_finite().fill_null(
        False
    ) & coord_x.is_between(
        -PITCH_HALF_LENGTH_METERS,
        PITCH_HALF_LENGTH_METERS,
        closed="both",
    ).fill_null(False)

    pitch_third = (
        pl.when(~valid_coordinate)
        .then(pl.lit(None, dtype=PITCH_THIRD_DTYPE))
        .when(coord_x <= -PITCH_THIRD_BOUNDARY_METERS)
        .then(pl.lit("Defensive", dtype=PITCH_THIRD_DTYPE))
        .when(coord_x <= PITCH_THIRD_BOUNDARY_METERS)
        .then(pl.lit("Middle", dtype=PITCH_THIRD_DTYPE))
        .otherwise(pl.lit("Attacking", dtype=PITCH_THIRD_DTYPE))
        .alias("pitch_third")
    )

    return df_in.with_columns(pitch_third)


def _infer_possession_ids(df_in: pl.LazyFrame) -> pl.LazyFrame:
    """Infer possessions using touch evidence and preserve source IDs."""
    schema = df_in.collect_schema()
    df_in = df_in.with_columns(
        *(
            pl.lit(None, dtype=pl.Boolean).alias(column)
            for column in TRACKING_ELIGIBILITY_COLUMNS[:2]
            if column not in schema
        ),
        *(
            pl.lit(False).alias(column)
            for column in TRACKING_ELIGIBILITY_COLUMNS[2:]
            if column not in schema
        ),
    )
    original_ids = "__eligibility_source_possession_ids"
    df_in = (
        df_in.sort(SORT_COLUMNS, maintain_order=True)
        .with_columns(
            pl.struct(POSSESSION_COLUMNS).alias(original_ids),
            pl.col(DISALLOWED_COLUMN).any().over(SORT_COLUMNS),
        )
        .with_columns(
            pl.col(DISALLOWED_COLUMN).cast(pl.UInt32).cum_sum()
            .over("game_id").alias(ELIGIBILITY_SEGMENT_COLUMN),
            pl.when(~pl.col(DISALLOWED_COLUMN))
            .then(pl.col(POSSESSION_COLUMNS)).name.keep(),
        )
        .with_columns(
            pl.col(ELIGIBILITY_SEGMENT_COLUMN).max().over(SORT_COLUMNS)
        )
    )
    end_frames = _overlapping_initial_touch_end_frames(df_in)
    if end_frames is not None:
        marker = "__sparse_initial_touch_end"
        source_ids = "__source_possession_ids"
        df_in = df_in.join(
            end_frames.with_columns(pl.lit(True).alias(marker)),
            on=("game_id", "game_event_id", "framenum"),
            how="left",
            maintain_order="left",
            validate="m:1",
        )
        omit_touch = (
            pl.col(marker).fill_null(False)
            & pl.col("possession_event_id").is_null()
            & (pl.col("possession_event_type") == "IT").fill_null(False)
        )
        df_in = df_in.with_columns(
            pl.struct(POSSESSION_COLUMNS).alias(source_ids),
            pl.when(~omit_touch).then(pl.col(POSSESSION_COLUMNS))
            .name.keep(),
        ).drop(marker)

    inferred = (
        df_in.pipe(fill_bounded_possessions_id, POSSESSION_COLUMNS)
        .pipe(propagate_successful_delivery_possession)
        .pipe(create_synthetic_final_pass_frame)
    )
    if end_frames is not None:
        inferred = inferred.with_columns(
            pl.col(source_ids).struct.field(*POSSESSION_COLUMNS)
        ).drop(source_ids)
    return inferred.with_columns(
        pl.col(original_ids).struct.field(*POSSESSION_COLUMNS)
    ).drop(original_ids)


def transform_possessions(
    df_in: pl.LazyFrame,
    *,
    frame_rate: FrameRateSpec,
    ball_reconciliation_tolerance_m: float | None = (
        DEFAULT_BALL_RECONCILIATION_TOLERANCE_M
    ),
) -> pl.LazyFrame:
    """Reconcile source ball estimates, add attacking direction, 
    normalize ball coordinates in terms of attack, interpolate 
    coordinates, label the pitch thirds, and then build possession 
    metrics.

    Use a 1.0 m primary planar reconciliation tolerance. Set
    ball_reconciliation_tolerance_m to None to disable it for
    sensitivity analysis. Reconcile before inference creates synthetic 
    endpoints."""
    return (
        df_in.pipe(validate_possession_columns)
        .pipe(
            reconcile_ball_coordinates,
            tolerance_m=ball_reconciliation_tolerance_m,
        )
        .pipe(_infer_possession_ids)
        .pipe(append_attacking_direction)
        .pipe(normalize_ball_coordinates)
        .pipe(interpolate_ball_coordinates)
        .pipe(label_pitch_thirds)
        .pipe(
            add_ball_metrics,
            ("dev_match_team_possession_id", ELIGIBILITY_SEGMENT_COLUMN),
            frame_rate=frame_rate,
        )
    )
