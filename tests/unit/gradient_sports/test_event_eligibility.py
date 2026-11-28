"""Regressions for disallowed events and conflicting tracking IDs."""

import polars as pl

from tempoctrl.gradient_sports.event_eligibility import (
    attach_tracking_eligibility,
)
from tempoctrl.gradient_sports.event_features import (
    create_num_challenges,
    create_pass_outcome,
)


def test_disallowed_intervals_survive_mixed_parent_keys() -> None:
    """Preserve eight tracking rows while excluding a void possession.

    A disallowed IT spans frames 2--4; its clearance at frame 4 has
    the goal's parent ID. An individually disallowed action is at 6.
    A second match reuses the IDs. Only frames 2, 3, 4, and 6 in match
    1 are excluded. This catches dependence on the failing exact join,
    missing interior frames, null-ID matches, and cross-match leakage.
    """
    events = pl.DataFrame({
        "game_id": [1, 1, 1, 1],
        "game_event_id": [10, 10, 11, 12],
        "possession_event_id": [None, 100, None, 200],
        "initialnonevent": [True, True, False, False],
        "nonevent": [None, True, None, True],
    }).lazy()
    tracking = pl.DataFrame({
        "game_id": [1] * 7 + [2],
        "framenum": [1, 2, 3, 4, 5, 6, 7, 2],
        "game_event_id": [None, 10, None, 11, None, 12, None, 10],
        "possession_event_id": [None, None, None, 100, None, 200,
                                None, None],
        "game_event": [
            {"start_frame": 2, "end_frame": 4} if i == 1 else
            {"start_frame": None, "end_frame": None}
            for i in range(8)
        ],
    }).lazy()
    result = attach_tracking_eligibility(tracking, events).collect()

    assert result.height == 8
    assert result["is_disallowed"].to_list() == [
        False, True, True, True, False, True, False, False,
    ]
    assert result.filter(pl.col("framenum") == 4).select(
        "game_event_id", "possession_event_id",
        "is_disallowed_possession", "is_disallowed_action",
    ).rows() == [(11, 100, True, True)]


def test_initial_flag_excludes_whole_player_possession() -> None:
    """Exclude all annotations sharing a disallowed player possession.

    Two parent events share player possession A; only one is explicitly
    disallowed. Possession B is valid. Expect A's two frames excluded
    and B retained, preventing a partially void possession from entering
    production under its original ID.
    """
    events = pl.DataFrame({
        "game_id": [1, 1, 1],
        "game_event_id": [10, 11, 12],
        "possession_event_id": [100, 101, 102],
        "match_team_player_possession_id": ["A", "A", "B"],
        "initialnonevent": [True, False, False],
        "nonevent": [False, False, False],
    }).lazy()
    tracking = events.select(
        "game_id", "game_event_id", "possession_event_id",
    ).with_row_index("framenum")
    result = attach_tracking_eligibility(tracking, events).collect()
    assert result["is_disallowed"].to_list() == [True, True, False]


def test_disallowed_actions_do_not_seed_event_features() -> None:
    """Count valid challenges and reject disallowed successful passes.

    One possession contains two CH actions, only one valid, and two
    completed PA actions, only one valid. Expect one challenge on all
    rows and only the valid pass marked successful. This prevents void
    actions altering pressure metadata or extending possession history.
    """
    events = pl.DataFrame({
        "gameid": [1] * 4,
        "match_team_player_possession_id": ["A"] * 4,
        "pe_possessioneventtype": ["CH", "CH", "PA", "PA"],
        "ge_initialnonevent": [False] * 4,
        "pe_nonevent": [False, True, True, False],
        "pe_passoutcometype": [None, None, "C", "C"],
        "pe_crossoutcometype": [None] * 4,
    })
    result = create_pass_outcome(create_num_challenges(events))
    assert result["defender_num_challenges"].to_list() == [1] * 4
    assert result["successful_pass_or_cross"].to_list() == [
        None, None, None, True,
    ]
