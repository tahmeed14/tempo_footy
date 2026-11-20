"""Test preservation and boundaries for conflicting possession frames."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.possessions_transform import (
    POSSESSION_COLUMNS,
    POSSESSION_CONFLICT_COLUMN,
    fill_bounded_possessions_id,
    propagate_successful_delivery_possession,
)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("conflict", ["team", "player", "both"])
def test_conflicts_preserve_annotations_and_block_bounded_fills(
    reverse: bool,
    conflict: str,
) -> None:
    """Preserve known IDs and do not fill through an ambiguous frame.

    Input has two disagreeing rows and one null row at frame 3, bounded
    by A at frames 1 and 5 with nulls at frames 2 and 4. Team, player,
    or both IDs conflict. Expect all three frame-3 rows flagged, source
    IDs preserved, and every null left null. Reversing input must not
    change the row-level result. Catch arbitrary winners, fills across
    conflicts, and combinations of unsupported team/player IDs.
    """
    teams = ["A", None, "A", "A", None, None, "A"]
    players = ["P", None, "P", "P", None, None, "P"]
    if conflict in ("team", "both"):
        teams[3] = "B"
    if conflict in ("player", "both"):
        players[3] = "Q"
    source = pl.DataFrame({
        "game_id": [1] * 7,
        "framenum": [1, 2, 3, 3, 3, 4, 5],
        POSSESSION_COLUMNS[0]: teams,
        POSSESSION_COLUMNS[1]: players,
    }).with_row_index("source_row")
    incoming = source.lazy().reverse() if reverse else source.lazy()

    result = fill_bounded_possessions_id(
        incoming, POSSESSION_COLUMNS
    ).collect().sort("source_row")

    assert_frame_equal(result.select(source.columns), source)
    assert result["dev_match_team_possession_id"].to_list() == teams
    assert result["dev_match_team_player_possession_id"].to_list() == players
    assert result[POSSESSION_CONFLICT_COLUMN].to_list() == [
        False, False, True, True, True, False, False,
    ]
    assert result.schema[POSSESSION_CONFLICT_COLUMN] == pl.Boolean
    assert not any(name.startswith("__") for name in result.columns)


@pytest.mark.parametrize("dtype", [pl.String, pl.Null])
def test_all_null_possessions_remain_unassigned_without_conflicts(
    dtype: pl.DataType,
) -> None:
    """Keep all-null possession data typed and free of false conflicts.

    Input has three null IDs in a String or Null column. Expect three
    null derived IDs with the same dtype and false conflict flags.
    Catch treating missing IDs as conflicting or fabricating fills.
    """
    source = pl.DataFrame({
        "game_id": [1, 1, 1],
        "framenum": [1, 2, 3],
        "possession_id": pl.Series([None, None, None], dtype=dtype),
    }).lazy()

    result = fill_bounded_possessions_id(source, "possession_id").collect()

    assert result["dev_possession_id"].to_list() == [None, None, None]
    assert result.schema["dev_possession_id"] == dtype
    assert result[POSSESSION_CONFLICT_COLUMN].to_list() == [False] * 3


def test_conflict_boundaries_stay_within_their_game() -> None:
    """Keep a conflict in one match from blocking another match's fills.

    Input has disagreeing IDs at game 1 frame 2 and one bounded null
    at the same frame in game 2. Expect only game 1 flagged and game 2
    filled with P. Catch grouping by frame alone or leaking boundaries.
    """
    source = pl.DataFrame({
        "game_id": [1, 1, 2, 2, 2],
        "framenum": [2, 2, 1, 2, 3],
        "possession_id": ["P", "Q", "P", None, "P"],
    }).lazy()

    result = fill_bounded_possessions_id(source, "possession_id").collect()

    assert result["dev_possession_id"].to_list() == ["P", "Q", "P", "P", "P"]
    assert result[POSSESSION_CONFLICT_COLUMN].to_list() == [
        True, True, False, False, False,
    ]


def test_equal_duplicate_annotations_are_shared_without_conflicts() -> None:
    """Share one distinct ID despite multiple copies at a frame.

    Input has P, null, P at frame 2, bounded by P at frames 1 and 3.
    Expect all five derived IDs equal P with false conflict flags and
    every raw row intact. Catch counting rows instead of distinct IDs.
    """
    source = pl.DataFrame({
        "game_id": [1] * 5,
        "framenum": [1, 2, 2, 2, 3],
        "possession_id": ["P", "P", None, "P", "P"],
    }).lazy()

    result = fill_bounded_possessions_id(source, "possession_id").collect()

    assert result["dev_possession_id"].to_list() == ["P"] * 5
    assert result[POSSESSION_CONFLICT_COLUMN].to_list() == [False] * 5
    assert result["possession_id"].to_list() == ["P", "P", None, "P", "P"]


@pytest.mark.parametrize("reverse", [False, True])
def test_delivery_history_resets_at_conflicts_and_can_restart(
    reverse: bool,
) -> None:
    """Do not propagate into or beyond conflicts using a stale delivery.

    Input has a successful P, conflicting P/Q annotations at frame 3,
    ambiguous nulls, P observed again without success, and a later new
    successful R. Expect P to extend before the conflict, no ambiguous
    fills or stale P revival afterward, and R to extend after its new
    success. Catch conflict seeding and order-dependent propagation.
    """
    ids = ["P", None, "P", "Q", None, None, "P", None, "R", "R", None]
    source = pl.DataFrame({
        "game_id": [1] * 11,
        "framenum": [1, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9],
        "match_team_player_possession_id": ids,
        "successful_pass_or_cross": [
            True, None, True, True, None, None, False, None,
            False, True, None,
        ],
    }).with_row_index("source_row")
    incoming = source.lazy().reverse() if reverse else source.lazy()

    result = (
        fill_bounded_possessions_id(
            incoming, "match_team_player_possession_id"
        )
        .pipe(propagate_successful_delivery_possession)
        .collect().sort("source_row")
    )

    assert_frame_equal(result.select(source.columns), source)
    assert result["dev_match_team_player_possession_id"].to_list() == [
        "P", "P", "P", "Q", None, None, "P", None, "R", "R", "R",
    ]
    assert not any(name.startswith("__") for name in result.columns)
