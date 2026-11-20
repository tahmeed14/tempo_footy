"""Test successful-delivery propagation at team possession boundaries."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.possessions_transform import (
    POSSESSION_CONFLICT_COLUMN,
    propagate_successful_delivery_possession,
)


@pytest.mark.parametrize("with_flags", [False, True])
@pytest.mark.parametrize(
    "team_column",
    ["match_team_possession_id", "dev_match_team_possession_id"],
)
def test_team_changes_reset_deliveries_without_reviving_old_seeds(
    team_column: str,
    with_flags: bool,
) -> None:
    """Stop propagation at known team changes and allow a fresh seed.

    Input has successful P in team A, unknown-player rows in team B,
    P reappearing without success in team A, and successful Q in team C
    followed by receiver R. Expect no P propagation in B or after A
    resumes, while Q extends until R starts. Test source/derived team
    columns with optional conflict flags. Preserve every source field
    and expose no work columns. Catch ignoring team boundaries or
    grouping by team ID instead of resetting chronological history.
    """
    ids = ["P", None, None, None, "P", None, "Q", None, "R", None]
    source = pl.DataFrame({
        "game_id": [1] * 10,
        "framenum": list(range(1, 11)),
        "match_team_player_possession_id": ids,
        "dev_match_team_player_possession_id": ids,
        team_column: ["A", None, "B", None, "A", None, "C", None, "C", "C"],
        "successful_pass_or_cross": [
            True, None, None, None, False, None, True, None, False, None,
        ],
    })
    if with_flags:
        source = source.with_columns(
            pl.lit(False).alias(POSSESSION_CONFLICT_COLUMN)
        )

    result = propagate_successful_delivery_possession(source.lazy()).collect()

    assert result["dev_match_team_player_possession_id"].to_list() == [
        "P", "P", None, None, "P", None, "Q", "Q", "R", None,
    ]
    unchanged = [
        name for name in source.columns
        if name != "dev_match_team_player_possession_id"
    ]
    assert_frame_equal(result.select(unchanged), source.select(unchanged))
    assert result.columns == source.columns


@pytest.mark.parametrize("teams", [[None] * 4, [None, None, "A", "B"]])
def test_missing_team_ids_do_not_invent_a_boundary(
    teams: list[str | None],
) -> None:
    """Retain propagation until two known team IDs actually differ.

    Input has successful P followed by three missing player IDs. Team
    IDs are all null or become A then B. Expect P throughout unknown
    rows and the first known A, but null at B. Catch treating missing
    team annotations or the first observed team as a change of team.
    """
    source = pl.DataFrame({
        "game_id": [1] * 4,
        "framenum": [1, 2, 3, 4],
        "match_team_player_possession_id": ["P", None, None, None],
        "dev_match_team_player_possession_id": ["P", None, None, None],
        "dev_match_team_possession_id": pl.Series(teams, dtype=pl.String),
        "successful_pass_or_cross": [True, None, None, None],
    }).lazy()

    result = propagate_successful_delivery_possession(source).collect()

    expected = ["P", "P", "P", None] if teams[-1] == "B" else ["P"] * 4
    assert result["dev_match_team_player_possession_id"].to_list() == expected


def test_derived_team_ids_take_precedence_and_existing_fills_survive() -> None:
    """Use derived team annotations and retain existing player fills.

    Input has stale constant raw team A but derived A/B/B IDs, successful
    P, a prefilled player Q at the boundary, and an unknown player after
    it. Expect P/Q/null, catching raw-team precedence, erasing bounded
    fills, or propagating P beyond a derived team boundary.
    """
    source = pl.DataFrame({
        "game_id": [1, 1, 1],
        "framenum": [1, 2, 3],
        "match_team_player_possession_id": ["P", None, None],
        "dev_match_team_player_possession_id": ["P", "Q", None],
        "match_team_possession_id": ["A", "A", "A"],
        "dev_match_team_possession_id": ["A", "B", "B"],
        "successful_pass_or_cross": [True, None, None],
    }).lazy()

    result = propagate_successful_delivery_possession(source).collect()

    assert result["dev_match_team_player_possession_id"].to_list() == [
        "P", "Q", None,
    ]
