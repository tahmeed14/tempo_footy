"""Reconcile nearby source estimates of one physical ball location."""

import math
from numbers import Real

import polars as pl

DEFAULT_BALL_RECONCILIATION_TOLERANCE_M = 1.0  # meters
BALL_RECONCILIATION_ROUNDOFF_M = 1e-12
BALL_RECONCILED_COLUMN = "ball_coordinates_reconciled"
BALL_SPREAD_COLUMN = "ball_coordinate_spread_m"
BALL_TOLERANCE_COLUMN = "ball_reconciliation_tolerance_m"
BALL_RECONCILIATION_COLUMNS = (
    BALL_RECONCILED_COLUMN, BALL_SPREAD_COLUMN, BALL_TOLERANCE_COLUMN,
)
_FRAME_KEY = ("game_id", "period", "framenum")
_PREFIX = "__ball_reconciliation_"
_X_COLUMN = _PREFIX + "x"
_Y_COLUMN = _PREFIX + "y"
_MEAN_X_COLUMN = _PREFIX + "mean_x"
_MEAN_Y_COLUMN = _PREFIX + "mean_y"


def _validate_tolerance(tolerance_m: float | None) -> float | None:
    """Validate the distance or preserve the disabled option."""
    if tolerance_m is None:
        return None
    if isinstance(tolerance_m, bool) or not isinstance(tolerance_m, Real):
        raise TypeError("tolerance_m must be a real number or None.")
    if not math.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("tolerance_m must be finite and nonnegative.")
    return float(tolerance_m)


def _validate_reconciliation_input(df_in: pl.LazyFrame) -> pl.Schema:
    """Validate the source schema and return ball struct fields."""
    schema = df_in.collect_schema()
    required = (*_FRAME_KEY, "balls_smooth")
    missing = [name for name in required if name not in schema]
    if missing:
        raise ValueError(f"Missing ball reconciliation columns: {missing}")
    if not schema["framenum"].is_numeric():
        raise TypeError("framenum must be numeric.")
    if any(
        name in BALL_RECONCILIATION_COLUMNS or name.startswith(_PREFIX)
        for name in schema
    ):
        raise ValueError("Ball reconciliation columns already exist.")
    ball_dtype = schema["balls_smooth"]
    if not isinstance(ball_dtype, pl.Struct):
        raise TypeError("balls_smooth must be a Struct.")
    fields = ball_dtype.to_schema()
    if not {"x", "y", "z", "visibility"} <= fields.keys():
        raise ValueError("balls_smooth requires x, y, z, and visibility.")
    if any(
        not fields[axis].is_numeric() and fields[axis] != pl.Null
        for axis in ("x", "y", "z")
    ):
        raise TypeError("Ball x, y, and z fields must be numeric.")
    return fields


def _frame_compatibility(
    df_in: pl.LazyFrame,
    ball_fields: pl.Schema,
) -> pl.LazyFrame:
    """Summarize coordinate finiteness and ball metadata at valid keys."""
    ball = pl.col("balls_smooth")
    finite = pl.all_horizontal(*(
        ball.struct.field(axis).cast(pl.Float64).is_finite()
        for axis in ("x", "y", "z")
    )).fill_null(False)
    metadata = pl.struct(*(
        ball.struct.field(name).alias(name)
        for name in ball_fields if name not in ("x", "y")
    ))
    valid_key = pl.all_horizontal(*(
        pl.col(name).is_not_null() for name in _FRAME_KEY
    )) & (
        pl.col("framenum").cast(pl.Float64).is_finite()
        & (pl.col("framenum") == pl.col("framenum").floor())
    )
    return df_in.filter(valid_key).group_by(_FRAME_KEY).agg(
        finite.all().alias(_PREFIX + "finite"),
        metadata.n_unique().alias(_PREFIX + "metadata_versions"),
        ball.struct.field("visibility").is_not_null().all()
        .alias(_PREFIX + "known_visibility"),
        ball.struct.field("z").n_unique().alias("height_versions"),
        ball.struct.field("visibility").n_unique()
        .alias("visibility_versions"),
        pl.struct(
            ball.struct.field("x"), ball.struct.field("y")
        ).n_unique().alias(_PREFIX + "versions"),
    )


def _compatible_frame_keys(
    df_in: pl.LazyFrame,
    ball_fields: pl.Schema,
) -> pl.LazyFrame:
    """Find conflicting keys meeting production compatibility rules."""
    return _frame_compatibility(df_in, ball_fields).filter(
        pl.col(_PREFIX + "finite")
        & pl.col(_PREFIX + "known_visibility")
        & (pl.col(_PREFIX + "metadata_versions") == 1)
        & (pl.col(_PREFIX + "versions") > 1)
    ).select(_FRAME_KEY)


def _distinct_coordinate_pairs(
    df_in: pl.LazyFrame,
    compatible_keys: pl.LazyFrame,
) -> pl.LazyFrame:
    """Return distinct coordinate pairs without event duplicates."""
    ball = pl.col("balls_smooth")
    return df_in.join(compatible_keys, on=_FRAME_KEY, how="semi").select(
        *_FRAME_KEY,
        ball.struct.field("x").cast(pl.Float64).alias(_X_COLUMN),
        ball.struct.field("y").cast(pl.Float64).alias(_Y_COLUMN),
    ).unique()


def _coordinate_diameters(pairs: pl.LazyFrame) -> pl.LazyFrame:
    """Measure the maximum planar distance at each physical key."""
    x_difference = pl.col(_X_COLUMN) - pl.col(_X_COLUMN + "_other")
    y_difference = pl.col(_Y_COLUMN) - pl.col(_Y_COLUMN + "_other")
    distance = (x_difference.pow(2) + y_difference.pow(2)).sqrt()
    return pairs.join(pairs, on=_FRAME_KEY, suffix="_other").group_by(
        _FRAME_KEY
    ).agg(
        distance.max().alias(BALL_SPREAD_COLUMN)
    )


def _coordinate_statistics(pairs: pl.LazyFrame) -> pl.LazyFrame:
    """Summarize distinct-pair means and diameters at each key."""
    means = pairs.group_by(_FRAME_KEY).agg(
        pl.col(_X_COLUMN).mean().alias(_MEAN_X_COLUMN),
        pl.col(_Y_COLUMN).mean().alias(_MEAN_Y_COLUMN),
    )
    return means.join(_coordinate_diameters(pairs), on=_FRAME_KEY)


def _within_reconciliation_tolerance(tolerance_m: float | None) -> pl.Expr:
    """Apply the production distance screen with roundoff allowance."""
    if tolerance_m is None:
        return pl.lit(False)
    return (
        pl.col(BALL_SPREAD_COLUMN)
        <= tolerance_m + BALL_RECONCILIATION_ROUNDOFF_M
    ).fill_null(False)


def coordinate_conflict_diagnostics(
    df_in: pl.LazyFrame,
    *,
    tolerance_m: float | None = DEFAULT_BALL_RECONCILIATION_TOLERANCE_M,
) -> pl.LazyFrame:
    """Measure conflicts and report each reconciliation requirement.

    Return one row per valid key with at least two distinct finite x/y
    pairs. Measure spread even when some copies have missing values or
    incompatible ball metadata. Report metadata agreement, finiteness,
    distance screening, and final eligibility. None disables eligibility
    while retaining diagnostic spreads. Preserve the input coordinates.
    """
    tolerance_m = _validate_tolerance(tolerance_m)
    ball_fields = _validate_reconciliation_input(df_in)
    compatibility = _frame_compatibility(df_in, ball_fields)
    ball = pl.col("balls_smooth")
    finite_xy = pl.all_horizontal(
        ball.struct.field("x").is_finite(),
        ball.struct.field("y").is_finite(),
    ).fill_null(False)
    pairs = _distinct_coordinate_pairs(
        df_in.filter(finite_xy),
        compatibility.select(_FRAME_KEY),
    )
    conflicts = pairs.group_by(_FRAME_KEY).len(
        name="finite_coordinate_versions"
    ).filter(pl.col("finite_coordinate_versions") > 1)
    pairs = pairs.join(conflicts.select(_FRAME_KEY), on=_FRAME_KEY, how="semi")
    return (
        conflicts.join(_coordinate_diameters(pairs), on=_FRAME_KEY)
        .join(compatibility, on=_FRAME_KEY)
        .select(
            *_FRAME_KEY,
            "finite_coordinate_versions",
            BALL_SPREAD_COLUMN,
            pl.col(_PREFIX + "finite").alias("all_xyz_finite"),
            "height_versions",
            "visibility_versions",
            pl.col(_PREFIX + "known_visibility").alias("all_visibility_known"),
            pl.col(_PREFIX + "metadata_versions")
            .alias("other_ball_field_versions"),
            (
                pl.col(_PREFIX + "known_visibility")
                & (pl.col(_PREFIX + "metadata_versions") == 1)
            ).alias("metadata_compatible"),
            pl.lit(tolerance_m, dtype=pl.Float64).alias(BALL_TOLERANCE_COLUMN),
        )
        .with_columns(
            _within_reconciliation_tolerance(tolerance_m)
            .alias("within_tolerance")
        )
        .with_columns(
            (
                pl.col("all_xyz_finite")
                & pl.col("metadata_compatible")
                & pl.col("within_tolerance")
            ).alias("reconciliation_eligible")
        )
        .sort(_FRAME_KEY)
    )


def _apply_reconciled_coordinates(
    df_in: pl.LazyFrame,
    statistics: pl.LazyFrame,
    tolerance_m: float,
) -> pl.LazyFrame:
    """Apply eligible means and metadata while preserving events."""
    result = df_in.join(
        statistics, on=_FRAME_KEY, how="left", validate="m:1",
        maintain_order="left",
    ).with_columns(
        _within_reconciliation_tolerance(tolerance_m)
        .alias(BALL_RECONCILED_COLUMN),
        pl.lit(tolerance_m).alias(BALL_TOLERANCE_COLUMN),
    )
    return result.with_columns(
        pl.col("balls_smooth").struct.with_fields(*(
            pl.when(pl.col(BALL_RECONCILED_COLUMN)).then(pl.col(mean))
            .otherwise(pl.col("balls_smooth").struct.field(axis))
            .alias(axis)
            for axis, mean in (("x", _MEAN_X_COLUMN), ("y", _MEAN_Y_COLUMN))
        ))
    ).drop(_MEAN_X_COLUMN, _MEAN_Y_COLUMN)


def reconcile_ball_coordinates(
    df_in: pl.LazyFrame,
    *,
    tolerance_m: float | None = DEFAULT_BALL_RECONCILIATION_TOLERANCE_M,
) -> pl.LazyFrame:
    """Average close ball estimates while preserving separate events.

    Group by game, period, and frame. Require all x/y/z values finite,
    known matching visibility, and agreement on every other ball field.
    Replace x/y only when the maximum pairwise planar separation is at
    most tolerance_m (allowing 1e-12 m of floating-point roundoff).
    Give each distinct x/y pair equal weight, independent of row copies.
    Leave incompatible or more distant estimates unchanged.

    None disables reconciliation. Record an applied flag, planar spread
    for compatible conflicting frames, and the configured tolerance.
    Preserve source row order, cardinality, and event annotations.
    Original coordinates remain in the unchanged integrated input.
    Reject previously annotated inputs to prevent accidental reruns.
    """
    tolerance_m = _validate_tolerance(tolerance_m)
    ball_fields = _validate_reconciliation_input(df_in)
    if tolerance_m is None:
        return df_in.with_columns(
            pl.lit(False).alias(BALL_RECONCILED_COLUMN),
            pl.lit(None, dtype=pl.Float64).alias(BALL_SPREAD_COLUMN),
            pl.lit(None, dtype=pl.Float64).alias(BALL_TOLERANCE_COLUMN),
        )

    compatible_keys = _compatible_frame_keys(df_in, ball_fields)
    pairs = _distinct_coordinate_pairs(df_in, compatible_keys)
    statistics = _coordinate_statistics(pairs)
    return _apply_reconciled_coordinates(df_in, statistics, tolerance_m)


