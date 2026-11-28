"""Tests for assembling model data from player possessions."""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports.modeldata import (
    EVENT_FEATURES,
    POSSESSION_COLUMNS,
    build_modeldata,
    join_event_features,
    join_possession_lookup,
    load_modeldata,
    prepare_events,
    validate_possession_ids,
)


def test_modeldata_selects_tempo_outcome_and_context() -> None:
    """Retain tempo and its movement evidence in the selection contract.

    The explicit field set guards against dropping the model outcome,
    its distance and duration, or chronological possession context.
    """
    assert {
        "ball_speed_tempo_player",
        "total_ball_displacement",
        "elapsed_frames",
        "player_possession_sequence_number",
        "elapsed_seconds_team_possession",
        "starting_pitch_third",
    }.issubset(POSSESSION_COLUMNS)


def test_build_modeldata_preserves_unmatched_player_possessions() -> None:
    """Preserve the base rows through both model-data joins.

    Behavior:
        An explicit partial-audit override retains every possession.

    Input:
        Three player possessions, event features for the first and
        third, and lookup metadata for the first and second.

    Expected:
        Three rows with null event or lookup values where a match is
        absent, and stable integer and string output dtypes.

    Guards against:
        Inner joins, dropped possessions, or a changed join order.
    """
    df_player_possessions = pl.DataFrame(
        {
            "game_id": [1, 1, 1],
            "match_team_possession_id": [10, 10, 20],
            "match_team_player_possession_id": ["p1", "p2", "p3"],
            "elapsed_frames": [12, 8, 5],
        }
    ).lazy()
    df_events = pl.DataFrame(
        {
            "game_id": [1, 1],
            "match_team_possession_id": [10, 20],
            "match_team_player_possession_id": ["p1", "p3"],
            "setpiecetype": ["OPEN_PLAY", "CORNER"],
        }
    ).lazy()
    df_lookup = pl.DataFrame(
        {
            "match_team_player_possession_id": ["p1", "p2"],
            "game_id": [1, 1],
            "opposition_teamname": ["United", "United"],
        }
    ).lazy()

    result = build_modeldata(
        df_player_possessions,
        df_events,
        df_lookup,
        allow_unmatched_metadata=True,
    ).collect()

    expected = pl.DataFrame(
        {
            "game_id": [1, 1, 1],
            "match_team_possession_id": [10, 10, 20],
            "match_team_player_possession_id": ["p1", "p2", "p3"],
            "elapsed_frames": [12, 8, 5],
            "setpiecetype": ["OPEN_PLAY", None, "CORNER"],
            "opposition_teamname": ["United", "United", None],
        }
    )
    assert_frame_equal(result, expected)


def test_join_event_features_rejects_duplicate_join_keys() -> None:
    """Reject event rows that would multiply player possessions.

    Behavior:
        The event join enforces one-to-one join-key cardinality.

    Input:
        One player possession and two events with its composite key.

    Expected:
        Collecting the lazy result raises a Polars compute error.

    Guards against:
        Accidental many-to-many joins and duplicated model rows.
    """
    df_player_possessions = pl.DataFrame(
        {
            "game_id": [1],
            "match_team_possession_id": [10],
            "match_team_player_possession_id": ["p1"],
        }
    ).lazy()
    df_events = pl.DataFrame(
        {
            "game_id": [1, 1],
            "match_team_possession_id": [10, 10],
            "match_team_player_possession_id": ["p1", "p1"],
            "event_number": [3, 4],
        }
    ).lazy()

    with pytest.raises(pl.exceptions.ComputeError, match="1:1 validation"):
        join_event_features(df_player_possessions, df_events).collect()


def test_join_possession_lookup_rejects_duplicate_keys() -> None:
    """Reject lookup rows that would multiply model rows.

    Behavior:
        The lookup join enforces one-to-one key cardinality.

    Input:
        One model row and two lookup rows for its possession ID.

    Expected:
        Collecting the lazy result raises a Polars compute error.

    Guards against:
        Duplicate lookup records silently expanding model data.
    """
    df_model = pl.DataFrame(
        {
            "match_team_player_possession_id": ["p1"],
            "game_id": [1],
            "elapsed_frames": [12],
        }
    ).lazy()
    df_lookup = pl.DataFrame(
        {
            "match_team_player_possession_id": ["p1", "p1"],
            "game_id": [1, 1],
            "opposition_teamname": ["United", "City"],
        }
    ).lazy()

    with pytest.raises(pl.exceptions.ComputeError, match="1:1 validation"):
        join_possession_lookup(df_model, df_lookup).collect()


def _event_rows() -> pl.DataFrame:
    """Build two agreeing p1 events in game 1 with full feature schema.

    Identity fields are known; unrelated attributes are null. Tests
    can vary ownership independently of attribute availability, with
    one representative row expected for the unmodified fixture.
    """
    values = {column: [None, None] for column in EVENT_FEATURES}
    values.update({
        "game_id": [1, 1], "match_team_possession_id": [10, 10],
        "match_team_player_possession_id": ["p1", "p1"],
        "player_id": [7, 7], "team_id": [20, 20],
        "event_number": [1, 2], "setpiecetype": ["Open Play"] * 2,
    })
    return pl.DataFrame(values)


@pytest.mark.parametrize("column,values", [
    ("match_team_possession_id", [10, 11]),
    ("player_id", [7, 8]), ("team_id", [20, 21]),
])
def test_prepare_events_rejects_conflicts_before_representative_selection(
    column: str,
    values: list[int],
) -> None:
    """Reject ownership contradictions instead of keeping an arbitrary row.

    Two event rows share a player-possession ID but disagree on team
    possession, player, or team. Expect an error before unique(first)
    hides the conflict. Catch silently corrupted representative events.
    """
    events = _event_rows().with_columns(pl.Series(column, values))
    with pytest.raises(ValueError, match="Conflicting possession IDs"):
        prepare_events(events.lazy())


def test_prepare_events_isolates_games_and_unknown_attributes() -> None:
    """Preserve repeated labels in separate games and unknown attributes.

    Two games reuse p1 with different players and teams. Expect two
    representative rows. Agreeing same-game events with a missing
    player attribute collapse normally. Catch global deduplication,
    cross-game conflict checks, and null attributes treated as conflicts.
    """
    events = _event_rows().with_columns(
        pl.Series("game_id", [1, 2]), pl.Series("player_id", [7, 8]),
        pl.Series("team_id", [20, 21]),
    )
    assert prepare_events(events.lazy()).collect().height == 2
    agreeing = _event_rows().with_columns(pl.Series("player_id", [7, None]))
    assert prepare_events(agreeing.lazy()).collect().height == 1


def test_team_possession_cannot_belong_to_multiple_teams() -> None:
    """Detect team-level conflicts even across distinct player possessions.

    p1 and p2 share one game/team-possession ID but have different teams.
    Expect rejection; checking only player-possession IDs would miss it.
    """
    events = _event_rows().with_columns(
        pl.Series("match_team_player_possession_id", ["p1", "p2"]),
        pl.Series("team_id", [20, 21]),
    )
    with pytest.raises(ValueError, match="Conflicting possession IDs"):
        validate_possession_ids(events.lazy(), dataset="test events")


@pytest.mark.parametrize("missing", ["event", "lookup"])
def test_build_modeldata_rejects_missing_known_metadata(missing: str) -> None:
    """Fail on missing records before context filters shrink the cohort.

    One complete p1 possession lacks either its event or lookup record;
    the other source is complete. Expect an error identifying the
    missing source and p1. Catch stale IDs silently producing nulls.
    """
    possessions = pl.DataFrame({
        "game_id": [1], "match_team_possession_id": [10],
        "match_team_player_possession_id": ["p1"],
    }).lazy()
    events = possessions
    lookup = pl.DataFrame({
        "game_id": [1], "match_team_player_possession_id": ["p1"],
        "opponent_id": [30],
    }).lazy()
    if missing == "event":
        events = events.filter(pl.lit(False))
    else:
        lookup = lookup.filter(pl.lit(False))
    pattern = f"Unexpected unmatched {missing}"
    with pytest.raises(ValueError, match=pattern) as error:
        build_modeldata(possessions, events, lookup)
    assert "p1" in str(error.value)


def test_matched_null_attributes_and_incomplete_keys_are_preserved() -> None:
    """Use record presence instead of nullable values to validate joins.

    One complete p1 matches metadata with unknown attributes; another
    row has no possession keys. Expect both rows retained, null values,
    unchanged left order, and no internal marker columns. Catch false
    missing-record errors and deletion of legitimate unmatched rows.
    """
    possessions = pl.DataFrame({
        "game_id": [1, 1], "match_team_possession_id": [10, None],
        "match_team_player_possession_id": ["p1", None],
    }).lazy()
    events = pl.DataFrame({
        "game_id": [1], "match_team_possession_id": [10],
        "match_team_player_possession_id": ["p1"], "setpiecetype": [None],
        "player_id": pl.Series([None], dtype=pl.Int64),
        "team_id": pl.Series([None], dtype=pl.Int64),
    }).lazy()
    lookup = pl.DataFrame({
        "game_id": [1], "match_team_player_possession_id": ["p1"],
        "opponent_id": [None], "player_id": [7], "team_id": [20],
    }).lazy()
    result = build_modeldata(possessions, events, lookup).collect()
    assert result.height == 2
    assert result["match_team_player_possession_id"].to_list() == ["p1", None]
    assert result["opponent_id"].null_count() == 2
    assert result["player_id"].null_count() == 2
    assert not any(
        column.startswith("__modeldata") for column in result.columns
    )


def test_partial_audit_override_does_not_allow_conflicting_ownership() -> None:
    """Allow intentionally missing records without bypassing ID integrity.

    Event rows assign p1 to two different team possessions. Expect a
    conflict even with allow_unmatched_metadata=True. Catch an override
    that disables every safeguard instead of only coverage checks.
    """
    events = _event_rows().with_columns(
        pl.Series("match_team_possession_id", [10, 11])
    ).lazy()
    with pytest.raises(ValueError, match="Conflicting possession IDs"):
        join_event_features(
            events.select(
                "game_id", "match_team_possession_id",
                "match_team_player_possession_id",
            ).head(1), events, allow_unmatched_metadata=True,
        )


def test_loader_rejects_stale_ids_without_overwriting_output(
    tmp_path: Path,
) -> None:
    """Preserve published output when known possession IDs do not match.

    Parquet inputs contain p1 movement and a p2 event, plus valid p1
    lookup metadata. Expect a missing-event error and the exact previous
    output bytes preserved. Exercise the production loader, preparation,
    and join checks before its write, catching partial publication.
    """
    values = {column: [None] for column in POSSESSION_COLUMNS}
    values.update({
        "game_id": [1], "match_team_possession_id": [10],
        "match_team_player_possession_id": ["p1"],
    })
    possessions = tmp_path / "possessions.parquet"
    events = tmp_path / "events.parquet"
    lookup = tmp_path / "lookup.parquet"
    output = tmp_path / "model.parquet"
    pl.DataFrame(values).write_parquet(possessions)
    _event_rows().head(1).with_columns(
        pl.lit("p2").alias("match_team_player_possession_id")
    ).write_parquet(events)
    pl.DataFrame({
        "game_id": [1], "match_team_player_possession_id": ["p1"],
        "player_id": [7], "playername": ["Player"], "team_id": [20],
        "teamname": ["Team"], "opponent_id": [30],
    }).write_parquet(lookup)
    output.write_bytes(b"previous model output")
    with pytest.raises(ValueError, match="Unexpected unmatched event"):
        load_modeldata(events, possessions, lookup, output)
    assert output.read_bytes() == b"previous model output"


@pytest.mark.parametrize("field", ["player_id", "team_id"])
def test_lookup_rejects_cross_source_identity_disagreement(field: str) -> None:
    """Reject matched IDs whose player or team disagrees across sources.

    One event-backed p1 has player 7/team 20; its lookup has either
    player 8 or team 21. Expect rejection before lookup identity columns
    are discarded. Catch conflicting ownership hidden by a successful
    key match, even when partial metadata matching is allowed.
    """
    model = pl.DataFrame({
        "game_id": [1], "match_team_player_possession_id": ["p1"],
        "player_id": [7], "team_id": [20],
    }).lazy()
    lookup = pl.DataFrame({
        "game_id": [1], "match_team_player_possession_id": ["p1"],
        "player_id": [7], "team_id": [20], "opponent_id": [30],
    }).with_columns(pl.lit(99).alias(field)).lazy()
    with pytest.raises(ValueError, match="identities disagree"):
        join_possession_lookup(model, lookup, allow_unmatched_metadata=True)
