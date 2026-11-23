"""Test physical-frame reconciliation independently of event
inference."""

import math

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from tempoctrl.gradient_sports.ball_coordinates import (
    BALL_RECONCILIATION_COLUMNS,
    reconcile_ball_coordinates,
)


def _observations(xs: list[float | None]) -> pl.DataFrame:
    """Build distinct event rows at one frame with typed ball metadata.

    Explicit x estimates share y/z/visibility; event IDs remain unique.
    This keeps tests focused on coordinates rather than schema
    inference.
    """
    size = len(xs)
    return pl.DataFrame({
        "game_id": [1] * size, "period": [1] * size,
        "framenum": [100] * size, "event_number": list(range(size)),
        "balls_smooth": [
            {"x": x, "y": 0.0, "z": 1.0, "visibility": "ESTIMATED"}
            for x in xs
        ],
    }, schema_overrides={
        "balls_smooth": pl.Struct({
            "x": pl.Float64, "y": pl.Float64, "z": pl.Float64,
            "visibility": pl.String,
        }),
    })


@pytest.mark.parametrize("reverse", [False, True])
def test_mean_weights_distinct_estimates_and_preserves_events(
    reverse: bool,
) -> None:
    """Give each estimate one vote, regardless of repeated event copies.

    Three ordered events contain x=0, 0, and 0.04. Expect three events
    with x=0.02, unchanged metadata, and applied flags. This catches row
    weighting, event loss, altered event order, and missing provenance.
    """
    source = _observations([0.0, 0.0, 0.04])
    if reverse:
        source = source.reverse()
    result = reconcile_ball_coordinates(source.lazy()).collect()

    assert result.height == 3
    assert_frame_equal(
        result.drop("balls_smooth", *BALL_RECONCILIATION_COLUMNS),
        source.drop("balls_smooth"),
    )
    assert result["balls_smooth"].struct.field("x").to_list() == [0.02] * 3
    assert result["balls_smooth"].struct.field("z").to_list() == [1.0] * 3
    assert result["balls_smooth"].struct.field("visibility").to_list() == (
        ["ESTIMATED"] * 3
    )
    assert result["ball_coordinates_reconciled"].to_list() == [True] * 3
    assert result["ball_coordinate_spread_m"].to_list() == [0.04] * 3
    assert result["ball_reconciliation_tolerance_m"].to_list() == [0.05] * 3


def test_real_example_uses_inclusive_planar_five_cm_limit() -> None:
    """Reconcile the observed 3-4-5 cm diagonal at the inclusive
    boundary.

    Two event rows have the match-10517 alternatives. Expect their
    stated
    midpoint and a 0.05 m diameter, catching axiswise tests or roundoff
    that accidentally excludes the motivating example.
    """
    source = _observations([44.23, 44.27]).with_columns(
        pl.col("balls_smooth").struct.with_fields(
            pl.Series("y", [-6.06, -6.09])
        )
    )
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert result["balls_smooth"].struct.field("x").to_list() == (
        pytest.approx([44.25, 44.25])
    )
    assert result["balls_smooth"].struct.field("y").to_list() == (
        pytest.approx([-6.075, -6.075])
    )
    assert result["ball_coordinates_reconciled"].to_list() == [True, True]


@pytest.mark.parametrize("xs", [[0.0, 0.04, 0.08], [0.0, 0.04, 0.041]])
def test_diameter_compares_every_pair_in_two_dimensions(
    xs: list[float],
) -> None:
    """Reject chains and diagonals whose full spread exceeds five cm.

    A chain spans 8 cm, or a 4.1-by-4.1 cm diagonal spans over 5 cm.
    Expect original balls and false flags, catching neighbor-only and
    separate per-axis tolerances that would incorrectly reconcile them.
    """
    source = _observations(xs)
    if xs[-1] == 0.041:
        source = source.with_columns(
            pl.col("balls_smooth").struct.with_fields(
                pl.Series("y", xs)
            )
        )
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert_frame_equal(result.select("balls_smooth"), source.select(
        "balls_smooth"
    ))
    assert not result["ball_coordinates_reconciled"].any()
    assert result["ball_coordinate_spread_m"][0] > 0.05


@pytest.mark.parametrize("axis,value", [
    ("x", None), ("y", math.nan), ("z", math.inf),
    ("z", 2.0), ("visibility", "VISIBLE"), ("visibility", None),
])
def test_incompatible_or_incomplete_ball_metadata_is_unchanged(
    axis: str, value: object,
) -> None:
    """Do not average partial, nonfinite, or incompatible observations.

    Two close estimates disagree in height/visibility or have a missing
    or nonfinite coordinate. Expect both balls unchanged and false
    flags,
    catching silent loss of missing or contradictory source evidence.
    """
    source = _observations([0.0, 0.04]).with_columns(
        pl.col("balls_smooth").struct.with_fields(
            pl.when(pl.col("event_number") == 1).then(pl.lit(value))
            .otherwise(pl.col("balls_smooth").struct.field(axis))
            .alias(axis)
        )
    )
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert_frame_equal(result.select("balls_smooth"), source.select(
        "balls_smooth"
    ))
    assert not result["ball_coordinates_reconciled"].any()
    assert result["ball_coordinate_spread_m"].null_count() == 2


@pytest.mark.parametrize("key", ["game_id", "period", "framenum"])
def test_physical_keys_do_not_mix_or_match_nulls(key: str) -> None:
    """Isolate matches, periods, and frames; leave null keys unassigned.

    Six interleaved rows have two valid groups and two null-key rows.
    Expect means 0.02 and 1.02 in original order and unchanged null
    rows.
    This catches cross-match/period averaging and null-key grouping.
    """
    source = _observations([0.0, 1.0, 5.0, 0.04, 1.04, 5.04])
    source = source.with_columns(pl.Series(key, [1, 2, None, 1, 2, None]))
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert result["event_number"].to_list() == list(range(6))
    assert result["balls_smooth"].struct.field("x").to_list() == (
        pytest.approx([0.02, 1.02, 5.0, 0.02, 1.02, 5.04])
    )
    assert result["ball_coordinates_reconciled"].to_list() == [
        True, True, False, True, True, False,
    ]


@pytest.mark.parametrize("tolerance,applied", [
    (None, False), (0.0, False), (0.01, False), (0.10, True),
])
def test_tolerance_supports_disabled_and_sensitivity_runs(
    tolerance: float | None, applied: bool,
) -> None:
    """Allow a disabled baseline and explicit alternative tolerances.

    Two estimates are 8 cm apart. Only the 10 cm setting should average
    them to 0.04. This catches ignored configuration and a changed
    default
    masquerading as a no-reconciliation sensitivity baseline.
    """
    source = _observations([0.0, 0.08])
    result = reconcile_ball_coordinates(
        source.lazy(), tolerance_m=tolerance
    ).collect()
    assert result["ball_coordinates_reconciled"].to_list() == [applied] * 2
    expected = [0.04, 0.04] if applied else [0.0, 0.08]
    assert result["balls_smooth"].struct.field("x").to_list() == expected
    assert result["ball_reconciliation_tolerance_m"].to_list() == (
        [tolerance] * 2
    )


@pytest.mark.parametrize("tolerance,error", [
    (True, TypeError), ("0.05", TypeError), (-0.01, ValueError),
    (math.nan, ValueError), (math.inf, ValueError),
])
def test_invalid_tolerance_is_rejected(
    tolerance: object, error: type[Exception],
) -> None:
    """Reject ambiguous or invalid configuration before query execution.

    A valid two-row input is paired with Boolean, text, negative, NaN,
    or
    infinite tolerance. Expect a clear exception, catching silent
    coercion
    or acceptance of a distance with no meaningful interpretation.
    """
    with pytest.raises(error, match="tolerance_m"):
        reconcile_ball_coordinates(
            _observations([0.0, 0.04]).lazy(), tolerance_m=tolerance
        )


def test_empty_and_agreeing_frames_are_not_marked_reconciled() -> None:
    """Handle empty inputs and identical repeated source balls.

    An empty typed input and two identical balls should retain their
    cardinality and have no true flags. This catches empty joins and
    marking duplicate events as conflicting coordinate observations.
    """
    source = _observations([1.0, 1.0])
    for incoming in (source, source.head(0)):
        result = reconcile_ball_coordinates(incoming.lazy()).collect()
        assert result.height == incoming.height
        assert not result["ball_coordinates_reconciled"].any()
        assert result.schema["ball_coordinates_reconciled"] == pl.Boolean


def test_extra_ball_metadata_disagreement_prevents_reconciliation() -> None:
    """Respect unrecognized provider metadata rather than dropping it.

    Close estimates have different quality labels. Expect unchanged x/y
    and both quality labels preserved, catching compatibility checks
    that
    consider only known z/visibility fields.
    """
    source = _observations([0.0, 0.04]).with_columns(
        pl.col("balls_smooth").struct.with_fields(
            pl.Series("quality", ["high", "low"])
        )
    )
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert_frame_equal(result.select("balls_smooth"), source.select(
        "balls_smooth"
    ))
    assert not result["ball_coordinates_reconciled"].any()


def test_second_reconciliation_cannot_overwrite_its_provenance() -> None:
    """Reject already-annotated data instead of erasing applied flags.

    A reconciled two-row query is passed back into the helper. Expect a
    clear error before execution, catching silent provenance loss once
    the original alternatives have already become identical means.
    """
    first = reconcile_ball_coordinates(_observations([0.0, 0.04]).lazy())
    with pytest.raises(ValueError, match="already exist"):
        reconcile_ball_coordinates(first)


@pytest.mark.parametrize("frame", [math.nan, math.inf, 1.5])
def test_invalid_physical_frames_are_not_reconciled(frame: float) -> None:
    """Leave nonfinite and fractional frame keys unchanged.

    Two close estimates share an invalid physical-frame number. Expect
    false flags and original coordinates, catching treatment of an
    invalid
    key as evidence of two measurements at the same physical instant.
    """
    source = _observations([0.0, 0.04]).with_columns(
        pl.lit(frame).alias("framenum")
    )
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert not result["ball_coordinates_reconciled"].any()
    assert result["balls_smooth"].struct.field("x").to_list() == [0.0, 0.04]


def test_null_typed_ball_coordinate_stays_missing() -> None:
    """Keep an entirely Null-typed height rather than inventing
    agreement.

    Two close estimates have Null-typed z. Expect unchanged balls and
    false flags, catching unsupported finite checks on Null fields or
    treating unknown height as a known compatible measurement.
    """
    source = _observations([0.0, 0.04]).with_columns(
        pl.col("balls_smooth").struct.with_fields(pl.lit(None).alias("z"))
    )
    result = reconcile_ball_coordinates(source.lazy()).collect()
    assert not result["ball_coordinates_reconciled"].any()
    assert_frame_equal(result.select("balls_smooth"), source.select(
        "balls_smooth"
    ))


def test_missing_period_is_rejected_instead_of_merging_halves() -> None:
    """Require the period component of the physical-frame key.

    Two close observations omit period. Expect a clear validation error,
    catching an implicit single-half assumption that could mix
    observations
    if a different provider resets frame numbering each half.
    """
    with pytest.raises(ValueError, match="period"):
        reconcile_ball_coordinates(_observations([0.0, 0.04]).drop(
            "period"
        ).lazy())
