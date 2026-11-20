"""Test lossless tracking ID conversion inside lazy queries."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.tracking_transform import (
    fill_game_id,
    recast_columns,
)

ID_COLUMNS = ("game_id", "game_event_id", "possession_event_id")


@pytest.mark.parametrize(
    ("ids", "expected_ids"),
    [
        ([None, 101, None], [101, 101, 101]),
        ([None, None, 101], [101, 101, 101]),
        ([101, None, None], [101, 101, 101]),
        ([101, 101], [101, 101]),
        ([None, None], [None, None]),
        ([], []),
    ],
)
def test_fill_game_id_fills_all_missing_positions_without_reordering(
    ids: list[int | None],
    expected_ids: list[int | None],
) -> None:
    """Fill leading, interior, and trailing nulls in a single match.

    Input has nullable Int32 IDs with one known match or no known IDs,
    and unsorted UInt32 frame numbers. Expect explicit filled IDs while
    retaining row count, order, dtypes, and all frame numbers. All-null
    and empty inputs stay unknown or empty. This catches leading nulls,
    invented match values, reordering, and empty-schema changes.
    """
    source = pl.DataFrame(
        {
            "game_id": pl.Series(ids, dtype=pl.Int32),
            "framenum": pl.Series([30, 10, 20][:len(ids)], dtype=pl.UInt32),
        }
    )
    expected = source.with_columns(
        pl.Series("game_id", expected_ids, dtype=pl.Int32)
    )

    result = fill_game_id(source.lazy())

    assert isinstance(result, pl.LazyFrame)
    assert_frame_equal(result.collect(), expected)
    assert_frame_equal(result.collect(engine="streaming"), expected)


@pytest.mark.parametrize("row_count", [0, 2])
def test_fill_game_id_preserves_entirely_null_dtype(row_count: int) -> None:
    """Keep unknown IDs unknown when no typed match value exists.

    Input is zero or two Null-typed game IDs. Expect the exact original
    frame and Null dtype, catching accidental ID invention or failures
    when no known value is available for either fill direction.
    """
    source = pl.DataFrame({"game_id": pl.Series([None] * row_count)})

    assert_frame_equal(fill_game_id(source.lazy()).collect(), source)


@pytest.mark.parametrize(
    "source_dtype", [pl.Float32, pl.Float64, pl.Int64, pl.String, pl.Null]
)
@pytest.mark.parametrize("empty", [False, True])
def test_tracking_recast_preserves_valid_values_nulls_and_schema(
    source_dtype: pl.DataType,
    empty: bool,
) -> None:
    """Cast valid IDs without changing rows, nulls, or unrelated fields.

    Input has whole-number IDs 101, null, and 0 in each key, or only
    nulls for Null dtype. Exercise integer, float, String, and empty
    inputs. Expect nullable Int32 keys, unchanged unsorted markers, and
    the same row/column order. This catches rejecting legitimate floats,
    changing unrelated columns, fabricating rows, or empty schema drift.
    """
    values = [None, None, None] if source_dtype == pl.Null else [101, None, 0]
    canonical = pl.DataFrame(
        {
            **{name: pl.Series(values, dtype=pl.Int32) for name in ID_COLUMNS},
            "marker": [3, 1, 2],
        }
    )
    if empty:
        canonical = canonical.head(0)
    source = canonical.cast({name: source_dtype for name in ID_COLUMNS})

    result = recast_columns(source.lazy())

    assert isinstance(result, pl.LazyFrame)
    assert_frame_equal(result.collect(), canonical)
    assert_frame_equal(result.collect(engine="streaming"), canonical)


@pytest.mark.parametrize("column", ID_COLUMNS)
@pytest.mark.parametrize(
    "invalid", [10.9, -10.9, float("nan"), float("inf"), -float("inf")]
)
@pytest.mark.parametrize("source_dtype", [pl.Float32, pl.Float64])
def test_tracking_recast_rejects_lossy_float_ids_lazily(
    column: str,
    invalid: float,
    source_dtype: pl.DataType,
) -> None:
    """Reject fractional and non-finite IDs at query execution.

    Input has three rows of valid Float IDs and one invalid value in
    the chosen key, alongside a null. Expect constructing a LazyFrame
    to succeed and collection to raise InvalidOperationError. This
    catches silent truncation, treating non-finite values as missing,
    validating only one key, or materializing rows before collection.
    """
    source = pl.DataFrame(
        {
            name: pl.Series(
                [101.0, None, invalid if name == column else 102.0],
                dtype=source_dtype,
            )
            for name in ID_COLUMNS
        }
    )

    result = recast_columns(source.lazy())

    assert isinstance(result, pl.LazyFrame)
    with pytest.raises(pl.exceptions.InvalidOperationError):
        result.collect()
    with pytest.raises(pl.exceptions.InvalidOperationError):
        result.collect(engine="streaming")


@pytest.mark.parametrize("column", ID_COLUMNS)
@pytest.mark.parametrize("invalid", [-2147483649, 2147483648])
@pytest.mark.parametrize("source_dtype", [pl.Int64, pl.Float64, pl.String])
def test_tracking_recast_retains_strict_overflow_checks(
    column: str,
    invalid: int,
    source_dtype: pl.DataType,
) -> None:
    """Reject IDs outside Int32 rather than wrapping or nulling them.

    Input is an integer, Float64, or String key immediately beyond the
    signed Int32 range, with valid values in the other keys. Expect
    InvalidOperationError on collection. This catches validation changes
    that weaken strict overflow behavior while fixing float truncation.
    """
    source = pl.DataFrame(
        {
            name: pl.Series(
                [invalid if name == column else 101], dtype=pl.Int64
            ).cast(source_dtype)
            for name in ID_COLUMNS
        }
    )

    with pytest.raises(pl.exceptions.InvalidOperationError):
        recast_columns(source.lazy()).collect()


def test_tracking_recast_accepts_int32_boundaries() -> None:
    """Accept exact Int32 extremes and preserve missing float IDs.

    Input has Float64 values -2147483648, 2147483647, and null in all
    keys. Expect those same values as Int32. This catches accidental
    rejection of valid boundary IDs by finite/whole-number validation.
    """
    values = [-2147483648, 2147483647, None]
    source = pl.DataFrame(
        {name: pl.Series(values, dtype=pl.Float64) for name in ID_COLUMNS}
    )
    expected = pl.DataFrame(
        {name: pl.Series(values, dtype=pl.Int32) for name in ID_COLUMNS}
    )

    assert_frame_equal(recast_columns(source.lazy()).collect(), expected)
