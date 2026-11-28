"""Transform model data and categorical reference levels."""

import math

import pandas as pd
import polars as pl

from tempoctrl.gradient_sports.tempo_metrics import finite_movement_segments

UPPER_TEMPO_MPS = 40.0
UPPER_SEGMENT_SPEED_MPS = 200.0
MODEL_POSSESSION_KEYS = (
    "game_id", "match_team_possession_id", "match_team_player_possession_id",
)

PITCH_THIRD_ORDER = pl.Enum(
    [
        "Middle",
        "Defensive",
        "Attacking",
    ]
)

SETPIECE_TYPE_ORDER = pl.Enum(
    [
        "Open Play",
        "Dead Ball",
    ]
)

BALL_HEIGHT_ORDER = pl.Enum(["Ground", "Air"])

PRESSURE_ORDER = pl.Enum(
    ["No Pressure", "Pressured (inc. Attempted Pressure)"]
)

DEFENDER_CHALLENGES_ORDER = pl.Enum(
    [
        "None",
        "1",
        "2+",
    ]
)

POSITION_GROUP_ORDER = pl.Enum(
    [
        "Midfielder",
        "Goalkeeper",
        "Centre Back",
        "Full Back",
        "Winger",
        "Forward",
    ]
)

PERIOD_ORDER = pl.Enum(["1", "2", "AET"])

MODEL_ENUM_COLUMNS = [
    "setpiecetype",
    "starting_pitch_third",
    "player_position_group",
    "first_touch_ballheight",
    "first_touch_defender_pressure_type",
    "defender_num_challenges",
    "game_period",
]


# FIXME:
def filter_model_data(
    df: pl.LazyFrame,
    *,
    upper_tempo_mps: float | None = UPPER_TEMPO_MPS,
) -> pl.LazyFrame:
    """Filter model inputs with an optional strict upper tempo bound.

    None retains every finite positive tempo passing the context rules.
    The production default is 40 m/s; sensitivity investigations
    can disable that bound without duplicating the other filters.
    """
    if upper_tempo_mps is not None and (
        isinstance(upper_tempo_mps, bool)
        or not math.isfinite(upper_tempo_mps) or upper_tempo_mps <= 0
    ):
        raise ValueError(
            "upper_tempo_mps must be finite and positive or None."
        )
    tempo = pl.col("ball_speed_tempo_player")
    filtered = df.filter(
        tempo.is_finite(), tempo > 0,
        pl.col("starting_pitch_third").is_not_null(),
        pl.col("setpiecetype") != "Drop Kick",
        pl.col("first_touch_ballheight") != "N/A",
        pl.col("setpiecetype") == "Open Play",
    )
    if upper_tempo_mps is not None:
        filtered = filtered.filter(tempo < upper_tempo_mps)
    return filtered


def filter_possessions_by_segment_speed(
    df: pl.LazyFrame,
    frames: pl.LazyFrame,
    *,
    upper_segment_speed_mps: float = UPPER_SEGMENT_SPEED_MPS,
) -> pl.LazyFrame:
    """Exclude whole player possessions containing a segment at the limit.

    Attribute finite movements to inferred owners, including synthetic
    pass endpoints. Group on game, team possession, and player
    possession. Require movement coverage for every input model key;
    stale or incomplete frame data must not silently bypass screening.
    Retain original model columns and values without recomputing BST.
    """
    if (
        isinstance(upper_segment_speed_mps, bool)
        or not math.isfinite(upper_segment_speed_mps)
        or upper_segment_speed_mps <= 0
    ):
        raise ValueError(
            "upper_segment_speed_mps must be finite and positive."
        )
    maxima = finite_movement_segments(frames).select(
        "game_id",
        pl.col("dev_match_team_possession_id")
        .alias("match_team_possession_id"),
        pl.col("dev_match_team_player_possession_id")
        .alias("match_team_player_possession_id"),
        "ball_speed",
    ).filter(pl.all_horizontal(
        pl.col(key).is_not_null() for key in MODEL_POSSESSION_KEYS
    )).group_by(MODEL_POSSESSION_KEYS).agg(
        pl.col("ball_speed").max().alias("__maximum_segment_speed_mps")
    ).collect().lazy()
    missing = df.select(MODEL_POSSESSION_KEYS).join(
        maxima.select(MODEL_POSSESSION_KEYS),
        on=MODEL_POSSESSION_KEYS, how="anti",
    ).limit(5).collect()
    if missing.height:
        raise ValueError(
            "Missing finite movement segments for model possessions: "
            f"{missing.to_dicts()}. Rebuild consistent model and frame data."
        )
    rejected = maxima.filter(
        pl.col("__maximum_segment_speed_mps") >= upper_segment_speed_mps
    ).select(MODEL_POSSESSION_KEYS)
    return df.join(
        rejected, on=MODEL_POSSESSION_KEYS, how="anti", maintain_order="left",
    )


def reclassify_setpiece_type(
    df: pl.LazyFrame | pl.DataFrame,
) -> pl.LazyFrame | pl.DataFrame:
    """Reclassify setpiece types into broader categories.

    Args:
        df (pl.LazyFrame | pl.DataFrame): Input DataFrame containing the
        'setpiecetype' column.

    Returns:
        pl.LazyFrame | pl.DataFrame: DataFrame with the 'setpiecetype'
        column reclassified.

    """
    return df.with_columns(
        pl.when(pl.col("setpiecetype") == "Open Play")
        .then(pl.lit("Open Play"))
        .otherwise(pl.lit("Dead Ball"))
        .alias("setpiecetype")
    )


def categorize_defender_num_challenges(
    df: pl.LazyFrame | pl.DataFrame,
) -> pl.LazyFrame | pl.DataFrame:
    """Categorize the number of defender challenges."""
    return df.with_columns(
        pl.when(pl.col("defender_num_challenges") == 0)
        .then(pl.lit("None"))
        .when(pl.col("defender_num_challenges") == 1)
        .then(pl.lit("1"))
        .when(pl.col("defender_num_challenges") >= 2)
        .then(pl.lit("2+"))
        .otherwise(None)
        .cast(DEFENDER_CHALLENGES_ORDER)
        .alias("defender_num_challenges")
    )


def lock_period_order(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast match periods to their modeled order."""
    return df.with_columns(pl.col("game_period").cast(PERIOD_ORDER))


def lock_setpiece_type_levels(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast set-piece types to their modeled order."""
    return df.with_columns(pl.col("setpiecetype").cast(SETPIECE_TYPE_ORDER))


def lock_ball_height_levels(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast ball-height values to their modeled order."""
    return df.with_columns(
        pl.col("first_touch_ballheight").cast(BALL_HEIGHT_ORDER)
    )


# FIXME: need to rename upstream
def lock_position_group_levels(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast position groups to their modeled order."""
    fixme = df.rename({"player_possession_group": "player_position_group"})

    return fixme.with_columns(
        pl.col("player_position_group").cast(POSITION_GROUP_ORDER)
    )


def lock_pitch_third_levels(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast pitch thirds to their modeled order."""
    return df.with_columns(
        pl.col("starting_pitch_third").cast(PITCH_THIRD_ORDER)
    )


def lock_pressure_levels(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast pressure values to their modeled order."""
    return df.with_columns(
        pl.col("first_touch_defender_pressure_type").cast(PRESSURE_ORDER)
    )


def lock_reference_levels(df: pl.LazyFrame) -> pl.LazyFrame:
    """Cast all categorical predictors to their modeled orders."""
    return (
        df.pipe(lock_setpiece_type_levels)
        .pipe(lock_pitch_third_levels)
        .pipe(lock_position_group_levels)
        .pipe(lock_ball_height_levels)
        .pipe(lock_pressure_levels)
        .pipe(lock_period_order)
    )


def add_log_sequence(
    df: pl.DataFrame,
    source_col: str = "player_possession_sequence_number",
) -> pl.DataFrame:
    """Add transformed and standardized possession-sequence variables.

    Creates:
        player_possession_sequence_log
        player_possession_sequence_log_z
    """
    log_col = "player_possession_sequence_log"
    z_col = "player_possession_sequence_log_z"

    df = df.with_columns(
        pl.col(source_col).cast(pl.Float64).log1p().alias(log_col)
    )

    df = df.with_columns(
        (
            (pl.col(log_col) - pl.col(log_col).mean()) / pl.col(log_col).std()
        ).alias(z_col)
    )

    return df


def polars_enum_to_ordered_pandas(
    pl_df: pl.DataFrame,
    columns: list[str] = MODEL_ENUM_COLUMNS,
) -> pd.DataFrame:
    """Convert a Polars DataFrame to an ordered pandas DataFrame.

    Preserve the category ordering of specified Polars Enum columns.
    """
    category_orders = {
        col: pl_df.schema[col].categories.to_list() for col in columns
    }

    pd_df = pl_df.to_pandas()

    for col, categories in category_orders.items():
        pd_df[col] = pd.Categorical(
            pd_df[col],
            categories=categories,
            ordered=True,
        )

    return pd_df


def transform_model_data(
    df: pl.LazyFrame | pl.DataFrame,
    *,
    upper_tempo_mps: float | None = UPPER_TEMPO_MPS,
) -> pl.LazyFrame | pl.DataFrame:
    """Curate model inputs with the 40 m/s BST default or an override.

    None disables only the upper BST bound for sensitivity analyses.
    Context filters, categorical levels, and sequence standardization
    are identical to the default production transformation. The model
    loader applies whole-possession segment screening before this step.
    """
    return (
        df.pipe(filter_model_data, upper_tempo_mps=upper_tempo_mps)
        .pipe(reclassify_setpiece_type)
        .pipe(categorize_defender_num_challenges)
        .pipe(lock_reference_levels)
        .pipe(add_log_sequence)
    )
