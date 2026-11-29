"""Test Gradient Sports event transformations."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from tempoctrl.gradient_sports import event_transform as event_transform_module
from tempoctrl.gradient_sports.event_transform import (
    add_possession_identifiers,
    create_team_possession_flag,
    drop_foul_events,
    reclassify_ballheight,
    transform_events,
)


@pytest.mark.parametrize("source_dtype", [pl.Null, pl.String])
@pytest.mark.parametrize("row_count", [0, 2])
def test_reclassify_ballheight_accepts_null_columns(
    source_dtype: pl.DataType,
    row_count: int,
) -> None:
    """Map null ball heights to N/A without changing event rows.

    Behavior:
        Accept both inferred Null and explicitly String-typed columns.

    Input:
        Zero or two null ball heights alongside UInt32 event numbers
        and String markers in their original, unsorted order.

    Expected:
        Zero or two output rows with String first_touch_ballheight
        values of N/A, no source height column, and unchanged metadata.

    Guards against:
        Replacement errors for Null dtype, empty-input failures, row
        loss or reordering, and incorrect output types.
    """
    events = pl.DataFrame(
        {
            "event_number": pl.Series([2, 1][:row_count], dtype=pl.UInt32),
            "it_initialheighttype": pl.Series(
                [None] * row_count, dtype=source_dtype
            ),
            "marker": pl.Series(["B", "A"][:row_count], dtype=pl.String),
        }
    )
    expected = pl.DataFrame(
        {
            "event_number": pl.Series([2, 1][:row_count], dtype=pl.UInt32),
            "marker": pl.Series(["B", "A"][:row_count], dtype=pl.String),
            "first_touch_ballheight": pl.Series(
                ["N/A"] * row_count, dtype=pl.String
            ),
        }
    )

    assert_frame_equal(reclassify_ballheight(events), expected)


def test_reclassify_ballheight_preserves_known_and_unknown_mappings() -> None:
    """Keep the established mapping while supporting null heights.

    Behavior:
        Classify known height codes and default unknowns and nulls.

    Input:
        Eight String-typed rows: A, H, L, V, G, M, UNKNOWN, and null.

    Expected:
        Four Air values, Ground, and three N/A values, in source order.
        The String output replaces the source column.

    Guards against:
        The Null-dtype fix changing existing mappings or leaking nulls.
    """
    events = pl.DataFrame(
        {
            "it_initialheighttype": [
                "A", "H", "L", "V", "G", "M", "UNKNOWN", None
            ]
        }
    )
    expected = pl.DataFrame(
        {
            "first_touch_ballheight": [
                "Air", "Air", "Air", "Air", "Ground", "N/A", "N/A", "N/A"
            ]
        }
    )

    assert_frame_equal(reclassify_ballheight(events), expected)


def test_event_after_out_starts_new_team_possession() -> None:
    """Restart possession after OUT while retaining all four event rows.
    """
    events = pl.DataFrame(
        {
            "gameid": [101, 101, 101, 101],
            "ge_teamid": [1, 1, 1, 1],
            "ge_setpiecetype": [None, None, None, None],
            "ge_gameeventtype": ["FIRSTKICKOFF", "OUT", "PASS", "PASS"],
        },
        schema_overrides={"ge_setpiecetype": pl.String},
    )

    result = create_team_possession_flag(events)

    assert_series_equal(
        result["ge_gameeventtype"],
        pl.Series(
            "ge_gameeventtype",
            ["FIRSTKICKOFF", "OUT", "PASS", "PASS"],
        ),
    )
    assert_series_equal(
        result["team_possession_start"],
        pl.Series("team_possession_start", [True, False, True, False]),
    )


def _possession_events(
    *,
    event_number: list[int],
    event_type: list[str],
    team_id: list[int | None],
    team_name: list[str | None],
    player_id: list[int | None],
) -> pl.DataFrame:
    """Build typed possession events from explicit identifiers and
    flags.
    """
    row_count = len(event_number)
    return pl.DataFrame(
        {
            "event_number": event_number,
            "gameid": [10517] * row_count,
            "ge_gameeventtype": event_type,
            "ge_setpiecetype": [None] * row_count,
            "ge_teamid": team_id,
            "ge_teamname": team_name,
            "ge_playerid": player_id,
        },
        schema_overrides={"ge_setpiecetype": pl.String},
    )


def test_pause_rows_do_not_create_gaps_in_possession_ids() -> None:
    """Keep pause IDs null and resume known teams without counter gaps.
    """
    events = _possession_events(
        event_number=[2291, 2292, 2293, 2294, 2295, 2296],
        event_type=["FIRSTKICKOFF", "OTB", "OUT", "SUB", "OTB", "OTB"],
        team_id=[363, 363, None, None, 363, 363],
        team_name=["France", "France", None, None, "France", "France"],
        player_id=[1789, 1789, None, None, 1789, 4012],
    )

    result = add_possession_identifiers(events)

    assert result["event_number"].to_list() == [
        2291,
        2292,
        2293,
        2294,
        2295,
        2296,
    ]
    assert result["team_possession_start"].to_list() == [
        True,
        False,
        False,
        False,
        True,
        False,
    ]
    assert result["match_team_possession_id"].to_list() == [
        "10517_France_1",
        "10517_France_1",
        None,
        None,
        "10517_France_2",
        "10517_France_2",
    ]
    assert result["match_team_player_possession_id"].to_list() == [
        "10517_France_1789_1",
        "10517_France_1789_1",
        None,
        None,
        "10517_France_1789_2",
        "10517_France_4012_3",
    ]


def test_normal_team_and_player_changes_keep_existing_behavior() -> None:
    """Assign explicit IDs for repeated players and a change of team."""
    events = _possession_events(
        event_number=[1, 2, 3, 4],
        event_type=["FIRSTKICKOFF", "PASS", "PASS", "PASS"],
        team_id=[1, 1, 1, 2],
        team_name=["Lions", "Lions", "Lions", "Tigers"],
        player_id=[11, 11, 12, 21],
    )

    result = add_possession_identifiers(events)

    assert result["match_team_possession_id"].to_list() == [
        "10517_Lions_1",
        "10517_Lions_1",
        "10517_Lions_1",
        "10517_Tigers_2",
    ]
    assert result["match_team_player_possession_id"].to_list() == [
        "10517_Lions_11_1",
        "10517_Lions_11_1",
        "10517_Lions_12_2",
        "10517_Tigers_21_3",
    ]


def test_pause_metadata_is_transparent_to_possession_counters() -> None:
    """Ignore a substitute annotation when continuing player possession.
    """
    events = _possession_events(
        event_number=[1, 2, 3],
        event_type=["FIRSTKICKOFF", "SUB", "PASS"],
        team_id=[1, 1, 1],
        team_name=["Lions", "Lions", "Lions"],
        player_id=[11, 99, 11],
    )

    result = add_possession_identifiers(events)

    assert result["team_possession_start"].to_list() == [True, False, False]
    assert result["match_team_possession_id"].to_list() == [
        "10517_Lions_1",
        None,
        "10517_Lions_1",
    ]
    assert result["match_team_player_possession_id"].to_list() == [
        "10517_Lions_11_1",
        None,
        "10517_Lions_11_1",
    ]


@pytest.mark.parametrize("delivery_type", ["PA", "CR"])
@pytest.mark.parametrize("outcome", ["C", "B", None])
@pytest.mark.parametrize("new_spell_action", ["IT", "CH", "PA"])
def test_new_parent_after_delivery_starts_same_player_spell(
    delivery_type: str,
    outcome: str | None,
    new_spell_action: str,
) -> None:
    """Separate same-player spells after any pass/cross attempt.

    Input has two spells by player 11, then player 12. An action after
    release within the first parent remains in that spell; the next
    parent starts at a touch, challenge, or delivery. Completion may be
    unknown.
    Expect IDs 1,1,1,2,2,3 in one team possession, preserving all rows.
    This catches merged spells, release-row splits, and success-only
    boundaries.
    """
    events = _possession_events(
        event_number=[1, 2, 3, 4, 5, 6],
        event_type=["OTB"] * 6,
        team_id=[1] * 6,
        team_name=["Lions"] * 6,
        player_id=[11, 11, 11, 11, 11, 12],
    ).with_columns(
        pl.Series("gameeventid", [10, 10, 10, 20, 20, 30]),
        pl.Series("pe_possessioneventtype", [
            "IT", delivery_type, "CH", new_spell_action, "PA", "IT",
        ]),
        pl.lit(outcome, dtype=pl.String).alias("pe_passoutcometype"),
        pl.lit(outcome, dtype=pl.String).alias("pe_crossoutcometype"),
    )

    result = add_possession_identifiers(events)

    assert result["match_team_player_possession_id"].to_list() == [
        "10517_Lions_11_1", "10517_Lions_11_1", "10517_Lions_11_1",
        "10517_Lions_11_2", "10517_Lions_11_2", "10517_Lions_12_3",
    ]
    assert result["match_team_possession_id"].to_list() == [
        "10517_Lions_1",
    ] * 6
    assert result.select(events.columns).equals(events)


@pytest.mark.parametrize(
    ("action", "initial_non", "action_non", "parent", "splits"),
    [
        ("CH", False, False, 10, False),
        ("PA", False, True, 10, False),
        ("CR", True, False, 10, False),
        ("PA", None, None, 10, True),
        ("PA", False, False, None, False),
    ],
)
def test_only_known_allowed_deliveries_seed_new_spells(
    action: str,
    initial_non: bool | None,
    action_non: bool | None,
    parent: int | None,
    splits: bool,
) -> None:
    """Require release evidence before splitting at a changed parent.

    Three same-player rows change parent twice. The first action may
    be a challenge, excluded delivery, or lack a parent ID. Expect a
    single split only for a known allowed delivery, with unknown flags
    permitted. This catches unconditional parent splits and repeated
    splits from an old release.
    """
    events = _possession_events(
        event_number=[1, 2, 3],
        event_type=["OTB"] * 3,
        team_id=[1] * 3,
        team_name=["Lions"] * 3,
        player_id=[11] * 3,
    ).with_columns(
        pl.Series("gameeventid", [parent, 20, 30], dtype=pl.Int64),
        pl.Series("pe_possessioneventtype", [action, "IT", "IT"]),
        pl.Series("ge_initialnonevent", [initial_non, False, False]),
        pl.Series("pe_nonevent", [action_non, False, False]),
    )

    result = add_possession_identifiers(events)

    last_id = "10517_Lions_11_2" if splits else "10517_Lions_11_1"
    assert result["match_team_player_possession_id"].to_list() == [
        "10517_Lions_11_1", last_id, last_id,
    ]


def test_delivery_boundaries_ignore_unknown_rows_and_isolate_matches() -> None:
    """Keep release history local while skipping unowned annotations.

    Interleave two matches with equal parent IDs. Match one releases,
    has a null-player annotation, then starts another same-player
    parent. Match two changes parent without a release. Expect only
    match one's new spell to split and the unowned row to stay null.
    This catches cross-match history and lost releases in null rows.
    """
    events = _possession_events(
        event_number=[1, 1, 2, 2, 3],
        event_type=["OTB"] * 5,
        team_id=[1] * 5,
        team_name=["Lions"] * 5,
        player_id=[11, 11, None, 11, 11],
    ).with_columns(
        pl.Series("gameid", [1, 2, 1, 2, 1]),
        pl.Series("gameeventid", [10, 10, 99, 20, 20]),
        pl.Series("pe_possessioneventtype", ["PA", "IT", None, "IT", "IT"]),
    )

    result = add_possession_identifiers(events)

    assert result["match_team_player_possession_id"].to_list() == [
        "1_Lions_11_1", "2_Lions_11_1", None,
        "2_Lions_11_1", "1_Lions_11_2",
    ]


def test_drop_foul_events_removes_only_supplemental_foul_rows() -> None:
    """Drop uppercase FOUL rows while preserving nulls and other types.
    """
    events = pl.DataFrame(
        {
            "event_number": [1, 2, 3, 4, 5],
            "ge_gameeventtype": ["PASS", "FOUL", None, "foul", "OUT"],
            "source_value": [10, 20, 30, 40, 50],
        },
        schema_overrides={"ge_gameeventtype": pl.String},
    )

    result = drop_foul_events(events)

    assert result.to_dict(as_series=False) == {
        "event_number": [1, 3, 4, 5],
        "ge_gameeventtype": ["PASS", None, "foul", "OUT"],
        "source_value": [10, 30, 40, 50],
    }
    assert result.schema == events.schema


def test_drop_foul_events_preserves_empty_input_schema() -> None:
    """Retain typed empty event columns when filtering foul rows."""
    events = pl.DataFrame(
        {
            "event_number": pl.Series([], dtype=pl.UInt32),
            "ge_gameeventtype": pl.Series([], dtype=pl.String),
        }
    )

    result = drop_foul_events(events)

    assert result.equals(events)
    assert result.schema == events.schema


def test_transform_events_runs_foul_filter_in_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filter FOUL rows through the production transform orchestration.
    """
    events = pl.DataFrame(
        {
            "event_number": [1, 2, 3],
            "ge_gameeventtype": ["PASS", "FOUL", "SHOT"],
        }
    )
    identity_steps = (
        "select_events_columns",
        "drop_pen_shootouts",
        "reclassify_period",
        "reclassify_ballheight",
        "reclassify_pressuretype",
        "reclassify_linesbrokentype",
        "reclassify_firsttouch",
        "rename_classes_setpieces",
        "add_possession_identifiers",
    )
    for step_name in identity_steps:
        monkeypatch.setattr(
            event_transform_module,
            step_name,
            lambda frame: frame,
        )

    result = transform_events(events)

    assert result["event_number"].to_list() == [1, 3]
