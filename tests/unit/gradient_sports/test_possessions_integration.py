"""Test Gradient Sports possession transformations."""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tempoctrl.gradient_sports import possessions_transform
from tempoctrl.gradient_sports.event_transform import (
    create_player_possession_id,
)
from tempoctrl.gradient_sports.possessions_load import (
    FRAME_LEVEL_ORDER,
    possessions_load,
)
from tempoctrl.gradient_sports.possessions_transform import (
    POSSESSION_CONFLICT_COLUMN,
    transform_possessions,
)
from tempoctrl.gradient_sports.tempo_metrics import aggregate_possession_tempo

BALL_DTYPE = pl.Struct(
    {
        "visibility": pl.String,
        "x": pl.Float64,
        "y": pl.Float64,
        "z": pl.Float64,
    }
)


def test_same_player_spells_keep_completed_delivery_movement() -> None:
    """Carry corrected event IDs through inference and tempo aggregation.

    Two completed passes by player 11 belong to separate parent events
    before player 12 receives. Ten tracking frames have unit x/y steps
    at one FPS, with unannotated flight frames before both receptions.
    Expect two synthetic endpoints, one at each reception, and player
    displacements of 4*sqrt(2), 4*sqrt(2), sqrt(2). Incoming movement
    belongs once to the delivering spell, even for the same player.
    This catches corrected IDs being merged or flight being lost or
    counted twice downstream.
    """
    events = pl.DataFrame({
        "gameid": [1] * 5,
        "gameeventid": [10, 10, 20, 20, 30],
        "ge_teamname": ["Lions"] * 5,
        "ge_playerid": [11, 11, 11, 11, 12],
        "match_possession_id": [1] * 5,
        "match_team_possession_id": ["team_1"] * 5,
        "pe_possessioneventtype": ["IT", "PA", "IT", "PA", "IT"],
    })
    ids = create_player_possession_id(events)[
        "match_team_player_possession_id"
    ].to_list()
    source = _tracking_frames({
        "game_id": [1] * 10,
        "framenum": list(range(10)),
        "match_team_possession_id": ["team_1"] * 10,
        "match_team_player_possession_id": [
            ids[0], None, ids[1], None, ids[2],
            None, ids[3], None, ids[4], ids[4],
        ],
        "successful_pass_or_cross": [
            False, None, True, None, False,
            None, True, None, False, False,
        ],
    })

    frames = transform_possessions(source, frame_rate=1.0).collect()
    synthetic = frames.filter("is_synthetic_pass_end")
    players = aggregate_possession_tempo(
        frames.lazy(), "player",
    ).collect().sort("player_possession_sequence_number")

    assert ids == [
        "1_Lions_11_1", "1_Lions_11_1", "1_Lions_11_2",
        "1_Lions_11_2", "1_Lions_12_3",
    ]
    assert frames.height == 12
    assert synthetic["framenum"].to_list() == [4, 8]
    assert synthetic["dev_match_team_player_possession_id"].to_list() == [
        ids[0], ids[2],
    ]
    assert players["match_team_player_possession_id"].to_list() == [
        ids[0], ids[2], ids[4],
    ]
    assert players["total_ball_displacement"].to_list() == pytest.approx(
        [4 * 2**0.5, 4 * 2**0.5, 2**0.5],
    )
    assert players["elapsed_frames"].to_list() == [4, 4, 1]
    assert players["ball_speed_tempo_player"].to_list() == pytest.approx(
        [2**0.5] * 3,
    )


@pytest.mark.parametrize("missing_neighbors", [False, True])
def test_disallowed_frame_resets_inference_and_movement(
    missing_neighbors: bool,
) -> None:
    """Retain excluded source rows without bridging their boundary.

    Five frames share a team. A successful passer at 2 is followed by
    a disallowed receiver at 3, then the original player at 4--5.
    Optionally remove coordinates at 2 and 4. Expect no synthetic pass
    endpoint, no derived possession at 3, and no movement or gap fill
    across 3. Source ownership remains available for audit. This catches
    stale delivery propagation and reconnecting a repeated valid ID.
    """
    source = _tracking_frames({
        "game_id": [1] * 5,
        "framenum": [1, 2, 3, 4, 5],
        "match_team_possession_id": ["team_1"] * 5,
        "match_team_player_possession_id": ["A", "A", "B", "A", "A"],
        "successful_pass_or_cross": [False, True, False, False, False],
        "is_disallowed": [False, False, True, False, False],
    })
    if missing_neighbors:
        source = source.with_columns(
            pl.col("balls_smooth").struct.with_fields(
                pl.when(pl.col("framenum").is_in([2, 4]))
                .then(None).otherwise(pl.field("x")).alias("x"),
                pl.when(pl.col("framenum").is_in([2, 4]))
                .then(None).otherwise(pl.field("y")).alias("y"),
            )
        )
    result = transform_possessions(source, frame_rate=30.0).collect()

    assert result.height == 5
    assert not result["is_synthetic_pass_end"].any()
    assert result["match_team_player_possession_id"].to_list() == [
        "A", "A", "B", "A", "A",
    ]
    assert result["dev_match_team_player_possession_id"].to_list() == [
        "A", "A", None, "A", "A",
    ]
    assert result["ball_displacement"][2] is None
    assert result["ball_displacement"][3] is None
    assert not result["balls_smooth"].struct.field("is_imputed").any()
    if not missing_neighbors:
        assert result["delta_frame"].to_list() == [None, 1, None, None, 1]


@pytest.fixture(autouse=True)
def stub_attacking_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply local direction metadata without reading private datasets.
    """
    directions = pl.DataFrame(
        {
            "match_team_possession_id": ["team_1", "team_2"],
            "attacking_team_direction": ["R", "R"],
        }
    ).lazy()
    monkeypatch.setattr(
        possessions_transform,
        "scan_processed_files",
        lambda *args, **kwargs: directions,
    )


def test_helpers_reset_on_disallowance_without_conflicts() -> None:
    """Reset standalone helpers when only disallowance marks a boundary.

    A completed pass is followed by a disallowed receiver, an empty
    frame, then a valid receiver. Expect no derived ID on the excluded
    frame or trailing gap and no synthetic endpoint. Original IDs remain
    intact. This catches helpers requiring an unrelated conflict flag
    before honoring known disallowance.
    """
    source = _tracking_frames({
        "game_id": [1] * 4,
        "framenum": [1, 2, 3, 4],
        "match_team_possession_id": ["team_1"] * 4,
        "match_team_player_possession_id": ["A", "B", None, "C"],
        "successful_pass_or_cross": [True, False, False, False],
        "is_disallowed": [False, True, False, False],
    })
    result = (
        possessions_transform.fill_bounded_possessions_id(
            source, possessions_transform.POSSESSION_COLUMNS,
        )
        .drop(POSSESSION_CONFLICT_COLUMN)
        .pipe(possessions_transform.propagate_successful_delivery_possession)
        .pipe(possessions_transform.create_synthetic_final_pass_frame)
        .collect()
    )
    assert result.height == 4
    assert not result["is_synthetic_pass_end"].any()
    assert result["dev_match_team_player_possession_id"].to_list() == [
        "A", None, None, "C",
    ]
    assert result["match_team_player_possession_id"].to_list() == [
        "A", "B", None, "C",
    ]


def _tracking_frames(data: dict[str, list[object]]) -> pl.LazyFrame:
    """Build typed tracking frames for possession transform tests.

    Behavior:
        Construct the required integrated tracking schema.

    Input:
        Explicit frame, event, possession, and outcome values.

    Expected:
        Missing optional test values receive stable typed defaults.

    Guards against:
        Schema inference changing the behavior being tested.
    """
    frame_count = len(data["game_id"])
    defaults: dict[str, list[object]] = {
        "period": [1] * frame_count,
        "balls_smooth": [
            {
                "visibility": "visible",
                "x": float(index),
                "y": float(index + 10),
                "z": 0.0,
            }
            for index in range(frame_count)
        ],
        "away_players_smooth": [[]] * frame_count,
        "home_players_smooth": [[]] * frame_count,
        "player_id": [None] * frame_count,
        "playername": [None] * frame_count,
        "team_id": [None] * frame_count,
        "teamname": [None] * frame_count,
        "hometeam": [None] * frame_count,
        "game_event_type": [None] * frame_count,
    }
    frame_data = {**defaults, **data}

    return pl.DataFrame(
        frame_data,
        schema_overrides={
            "game_id": pl.Int32,
            "period": pl.Int64,
            "framenum": pl.Int64,
            "event_number": pl.UInt32,
            "possession_event_id": pl.Int32,
            "match_team_possession_id": pl.String,
            "match_team_player_possession_id": pl.String,
            "possession_event_type": pl.String,
            "successful_pass_or_cross": pl.Boolean,
            "balls_smooth": BALL_DTYPE,
            "away_players_smooth": pl.List(pl.Int64),
            "home_players_smooth": pl.List(pl.Int64),
            "player_id": pl.Int64,
            "playername": pl.String,
            "team_id": pl.Int64,
            "teamname": pl.String,
            "hometeam": pl.Boolean,
            "game_event_type": pl.String,
        },
    ).lazy()


def test_fills_internal_team_and_player_gaps_independently() -> None:
    """Fill only gaps enclosed by matching IDs.

    Behavior:
        Evaluate team- and player-possession gaps independently.

    Input:
        One gap enclosed by the same team and player, followed by a gap
        enclosed by one team but two different players.

    Expected:
        Both IDs fill in the first gap; only the team ID fills in the
        second gap. Raw source identifiers remain unchanged.

    Guards against:
        Unconditional forward filling or coupling the two ID columns.
    """
    frames = _tracking_frames(
        {
            "game_id": [1] * 7,
            "period": [1] * 7,
            "framenum": [1, 2, 3, 4, 5, 6, 7],
            "event_number": [1, None, 2, 3, None, 4, None],
            "possession_event_id": [10, None, 11, 12, None, 13, None],
            "match_team_possession_id": [
                "team_1",
                None,
                "team_1",
                "team_1",
                None,
                "team_1",
                None,
            ],
            "match_team_player_possession_id": [
                "player_a",
                None,
                "player_a",
                "player_b",
                None,
                "player_c",
                None,
            ],
            "possession_event_type": [
                "BC",
                None,
                "CH",
                "BC",
                None,
                "CH",
                None,
            ],
            "successful_pass_or_cross": [None] * 7,
        }
    )

    result = transform_possessions(
        frames,
        frame_rate=29.97,
    ).collect()

    assert result.height == 7
    assert result["match_team_player_possession_id"].to_list() == [
        "player_a",
        None,
        "player_a",
        "player_b",
        None,
        "player_c",
        None,
    ]
    assert result["dev_match_team_player_possession_id"].to_list() == [
        "player_a",
        "player_a",
        "player_a",
        "player_b",
        None,
        "player_c",
        None,
    ]
    assert result["dev_match_team_possession_id"].to_list() == [
        "team_1",
        "team_1",
        "team_1",
        "team_1",
        "team_1",
        "team_1",
        None,
    ]


def test_successful_pass_adds_passer_at_receiver_frame() -> None:
    """Add a shared-frame endpoint for a successful pass.

    Behavior:
        Extend the passer over intervening null frames and insert one
        passer-attributed row at the receiver's first frame.

    Input:
        A successful pass, one null frame, and the receiver's
        possession.

    Expected:
        The synthetic row copies only the receiver-frame ball
        coordinates
        and frame identity while retaining derived passer possession
        IDs. Other source metadata remains null. The original receiver
        row remains unchanged.

    Guards against:
        Losing delivery distance, overwriting the receiver, or copying
        receiver event metadata into the passer's synthetic row.
    """
    receiver_ball = {
        "visibility": "visible",
        "x": 42.5,
        "y": 11.0,
        "z": 0.25,
    }
    frames = _tracking_frames(
        {
            "game_id": [1, 1, 1],
            "period": [1, 1, 1],
            "framenum": [10, 11, 12],
            "event_number": [1, None, 2],
            "possession_event_id": [10, None, 11],
            "match_team_possession_id": ["team_1", None, "team_1"],
            "match_team_player_possession_id": [
                "player_a",
                None,
                "player_b",
            ],
            "possession_event_type": ["PA", None, "IT"],
            "successful_pass_or_cross": [True, None, None],
            "balls_smooth": [
                {
                    "visibility": "visible",
                    "x": 10.0,
                    "y": 5.0,
                    "z": 0.0,
                },
                {
                    "visibility": "visible",
                    "x": 25.0,
                    "y": 8.0,
                    "z": 0.1,
                },
                receiver_ball,
            ],
            "player_id": [101, None, 202],
            "playername": ["Passer", None, "Receiver"],
            "team_id": [7, None, 7],
            "teamname": ["Home", None, "Home"],
            "hometeam": [True, None, True],
            "game_event_type": ["PASS", None, "RECEIVE"],
        }
    )

    result = transform_possessions(
        frames,
        frame_rate=29.97,
    ).collect()
    synthetic = result.filter("is_synthetic_pass_end")
    receiver = result.filter(
        (pl.col("framenum") == 12) & ~pl.col("is_synthetic_pass_end")
    )

    assert result["framenum"].to_list() == [10, 11, 12, 12]
    assert result["is_synthetic_pass_end"].to_list() == [
        False,
        False,
        True,
        False,
    ]
    assert (
        result.filter(pl.col("framenum") == 11)[
            "dev_match_team_player_possession_id"
        ].item()
        == "player_a"
    )
    assert synthetic["balls_smooth"].item() == {
        **receiver_ball, "is_imputed": False,
    }
    assert synthetic["player_id"].item() is None
    assert synthetic["playername"].item() is None
    assert synthetic["team_id"].item() is None
    assert synthetic["teamname"].item() is None
    assert synthetic["hometeam"].item() is None
    assert synthetic["match_team_possession_id"].item() is None
    assert synthetic["match_team_player_possession_id"].item() is None
    assert synthetic["possession_event_id"].item() is None
    assert synthetic["possession_event_type"].item() is None
    assert synthetic["game_event_type"].item() is None
    assert synthetic["dev_match_team_possession_id"].item() == "team_1"
    assert (
        synthetic["dev_match_team_player_possession_id"].item()
        == "player_a"
    )
    assert receiver["player_id"].item() == 202
    assert receiver["playername"].item() == "Receiver"
    assert (
        receiver["dev_match_team_player_possession_id"].item()
        == "player_b"
    )


def test_repeated_passer_annotation_does_not_stop_extension() -> None:
    """Keep extending after repeated annotations of the same possession.

    Behavior:
        Start a new propagation segment only when the observed player-
        possession identifier changes.

    Input:
        A successful-pass event, a repeated raw passer ID, a null frame,
        and then a receiver possession.

    Expected:
        The null frame retains the passer's effective possession ID.

    Guards against:
        Treating every non-null annotation as a new possession boundary.
    """
    frames = _tracking_frames(
        {
            "game_id": [1, 1, 1, 1],
            "period": [1, 1, 1, 1],
            "framenum": [1, 2, 3, 4],
            "event_number": [1, None, None, 2],
            "possession_event_id": [10, None, None, 11],
            "match_team_possession_id": [
                "team_1",
                "team_1",
                None,
                "team_1",
            ],
            "match_team_player_possession_id": [
                "player_a",
                "player_a",
                None,
                "player_b",
            ],
            "possession_event_type": ["PA", None, None, "IT"],
            "successful_pass_or_cross": [True, None, None, None],
            "player_id": [101, None, None, 102],
            "playername": ["A", None, None, "B"],
            "team_id": [7, None, None, 7],
            "teamname": ["Home", None, None, "Home"],
            "hometeam": [True, None, None, True],
        }
    )

    result = transform_possessions(
        frames,
        frame_rate=29.97,
    ).collect()

    assert (
        result.filter(pl.col("framenum") == 3)[
            "dev_match_team_player_possession_id"
        ].item()
        == "player_a"
    )
    assert result["is_synthetic_pass_end"].sum() == 1


def test_includes_crosses_and_excludes_failed_passes() -> None:
    """Extend successful crosses but not unsuccessful passes.

    Behavior:
        Treat ``CR`` as eligible alongside ``PA`` and require true
        success.

    Input:
        Separate games containing a successful cross and a failed pass.

    Expected:
        Only the cross receives an extension and synthetic endpoint.

    Guards against:
        Excluding crosses or treating false outcomes as successful.
    """
    frames = _tracking_frames(
        {
            "game_id": [1, 1, 1, 2, 2, 2],
            "period": [1] * 6,
            "framenum": [1, 2, 3, 1, 2, 3],
            "event_number": [1, None, 2, 1, None, 2],
            "possession_event_id": [10, None, 11, 20, None, 21],
            "match_team_possession_id": [
                "team_1",
                None,
                "team_1",
                "team_2",
                None,
                "team_2",
            ],
            "match_team_player_possession_id": [
                "crosser",
                None,
                "receiver_1",
                "passer",
                None,
                "receiver_2",
            ],
            "possession_event_type": [
                "CR",
                None,
                "IT",
                "PA",
                None,
                "IT",
            ],
            "successful_pass_or_cross": [
                True,
                None,
                None,
                False,
                None,
                None,
            ],
            "player_id": [101, None, 102, 201, None, 202],
            "playername": ["A", None, "B", "C", None, "D"],
            "team_id": [7, None, 7, 8, None, 8],
            "teamname": ["Home", None, "Home", "Away", None, "Away"],
            "hometeam": [True, None, True, False, None, False],
        }
    )

    result = transform_possessions(
        frames,
        frame_rate=29.97,
    ).collect()
    game_one = result.filter(pl.col("game_id") == 1)
    game_two = result.filter(pl.col("game_id") == 2)

    assert game_one["is_synthetic_pass_end"].sum() == 1
    assert (
        game_one.filter(pl.col("framenum") == 2)[
            "dev_match_team_player_possession_id"
        ].item()
        == "crosser"
    )
    assert game_two["is_synthetic_pass_end"].sum() == 0
    assert (
        game_two.filter(pl.col("framenum") == 2)[
            "dev_match_team_player_possession_id"
        ].item()
        is None
    )


def test_preserves_duplicates_and_adds_one_synthetic_row() -> None:
    """Preserve source duplicates and create one delivery endpoint.

    Behavior:
        Calculate state once per frame and restore duplicate
        annotations.

    Input:
        Two identical successful-pass rows and one receiver row.

    Expected:
        All source rows remain and exactly one synthetic row is added.

    Guards against:
        Accidental deduplication or a many-to-many synthetic-row join.
    """
    frames = _tracking_frames(
        {
            "game_id": [1, 1, 1],
            "period": [1, 1, 1],
            "framenum": [1, 1, 2],
            "event_number": [1, 1, 2],
            "possession_event_id": [10, 10, 11],
            "match_team_possession_id": ["team_1", None, "team_1"],
            "match_team_player_possession_id": [
                "player_a",
                None,
                "player_b",
            ],
            "possession_event_type": ["PA", "PA", "IT"],
            "successful_pass_or_cross": [True, True, None],
            "player_id": [101, 101, 102],
            "playername": ["A", "A", "B"],
            "team_id": [7, 7, 7],
            "teamname": ["Home"] * 3,
            "hometeam": [True] * 3,
        }
    )

    result = transform_possessions(
        frames,
        frame_rate=29.97,
    ).collect()

    assert result.height == 4
    assert result["is_synthetic_pass_end"].sum() == 1
    assert result.filter(~pl.col("is_synthetic_pass_end")).height == 3
    duplicate = result.filter(
        (pl.col("framenum") == 1)
        & pl.col("match_team_player_possession_id").is_null()
    )
    assert (
        duplicate["dev_match_team_player_possession_id"].item()
        == "player_a"
    )
    assert duplicate["is_synthetic_pass_end"].item() is False
    assert duplicate["player_id"].item() == 101


def test_rejects_missing_required_columns() -> None:
    """Reject input that cannot support possession transformation.

    Behavior:
        Validate required columns before constructing the lazy pipeline.

    Input:
        A LazyFrame containing only a game identifier.

    Expected:
        A ``ValueError`` names the missing possession columns.

    Guards against:
        Deferred, unclear column-not-found errors during collection.
    """
    frames = pl.DataFrame({"game_id": [1]}).lazy()

    with pytest.raises(ValueError, match="Missing possession columns"):
        transform_possessions(frames, frame_rate=29.97)


@pytest.mark.parametrize("tolerance,expected_x,applied", [
    (0.05, 0.05, True), (None, 0.03, False), (0.01, 0.03, False),
])
def test_reconciliation_precedes_synthetic_endpoints_and_is_published(
    tmp_path: Path,
    tolerance: float | None,
    expected_x: float,
    applied: bool,
) -> None:
    """Publish reconciled receiver observations and a matching endpoint.

    Starting datasets:
        Three integrated events contain a successful passer at frame 1
        and two receiver annotations at frame 2, with ball x=0.03/0.07.
        Local metadata supplies one attacking direction at 25 FPS.

    Expected:
        The real loader publishes four frame rows and both tempo files.
        The three source event IDs survive with no unmatched metadata.
        Under 5 cm, both receiver rows and the synthetic endpoint use
        x=0.05 and carry applied flags; None/1 cm retain source x values
        and the existing first-copy endpoint. Period, spread, tolerance,
        and flags appear in the frame schema. The passer's endpoint speed
        is 1.25 m/s when enabled and 0.75 m/s otherwise.

    Guards against:
        Reconciliation after synthetic insertion, collapsed events,
        ignored configuration, and lost provenance during publication.
    """
    source = _tracking_frames({
        "game_id": [1, 1, 1], "framenum": [1, 2, 2],
        "event_number": [1, 2, 3],
        "game_event_id": [10, 20, 20],
        "formattedgameclock": ["00:00", "00:01", "00:01"],
        "possession_event_id": [10, 20, 21],
        "match_team_possession_id": ["team_1"] * 3,
        "match_team_player_possession_id": ["passer", "receiver", "receiver"],
        "possession_event_type": ["PA", "IT", "CH"],
        "successful_pass_or_cross": [True, None, None],
        "balls_smooth": [
            {"visibility": "ESTIMATED", "x": x, "y": 0.0, "z": 1.0}
            for x in [0.0, 0.03, 0.07]
        ],
    }).collect()
    input_path = tmp_path / "1.parquet"
    source.write_parquet(input_path)
    paths = possessions_load(
        input_path, "frames.parquet", output_dir=tmp_path / "analysis",
        frame_rate={1: 25.0}, ball_reconciliation_tolerance_m=tolerance,
    )
    assert len(paths) == 3
    assert all(path.is_file() for path in paths)
    result = pl.read_parquet(paths[0])
    assert result.columns == list(FRAME_LEVEL_ORDER)
    assert result.height == 4
    assert result["period"].to_list() == [1, 1, 1, 1]
    originals = result.filter(~pl.col("is_synthetic_pass_end"))
    assert originals["possession_event_id"].to_list() == [10, 20, 21]
    synthetic = result.filter("is_synthetic_pass_end")
    assert synthetic["balls_smooth"].struct.field("x").item() == (
        pytest.approx(expected_x)
    )
    assert synthetic["ball_speed"].item() == pytest.approx(expected_x * 25)
    assert synthetic["ball_coordinates_reconciled"].item() is applied
    assert synthetic["ball_reconciliation_tolerance_m"].item() == tolerance
    assert originals["ball_coordinates_reconciled"].to_list() == [
        False, applied, applied,
    ]
    receiver_x = originals.filter(pl.col("framenum") == 2)[
        "balls_smooth"
    ].struct.field("x").to_list()
    assert receiver_x == pytest.approx(
        [0.05, 0.05] if applied else [0.03, 0.07]
    )
    assert_frame_equal(pl.read_parquet(input_path), source)


@pytest.mark.parametrize("reverse", [False, True])
def test_conflict_flags_survive_transforms_and_publication(
    tmp_path: Path,
    reverse: bool,
) -> None:
    """Preserve conflicts through the real possession loader and writer.

    Starting datasets:
        Twelve integrated rows include a successful passer, conflicting
        team/player IDs at frame 3, later unseeded observations, and a
        new successful delivery ending at frame 10. A fixture supplies
        unique attacking directions for both teams.

    Expected:
        Publish all three outputs. Frame output has FRAME_LEVEL_ORDER,
        twelve original rows and one synthetic endpoint at frame 10.
        All source annotations survive, the three conflict rows are
        flagged, and ambiguous rows retain null derived IDs. No endpoint
        appears at or across the conflict; the valid new endpoint has a
        false conflict flag. Input reversal gives the same ownership.

    Guards against:
        Lost diagnostic columns, stale delivery history, synthetic rows
        created from arbitrary conflict winners, and dropped records.
        Exercises scanning, filling, propagation, synthetic endpoints,
        interpolation, movement metrics, aggregation, and publication.
    """
    source = _tracking_frames({
        "game_id": [1] * 12,
        "period": [1] * 12,
        "framenum": [1, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10],
        "game_event_id": [1] * 12,
        "player_id": list(range(1, 13)),
        "event_number": list(range(1, 13)),
        "possession_event_id": [10] * 12,
        "formattedgameclock": ["00:01"] * 12,
        "match_team_possession_id": [
            "team_1", None, "team_1", "team_2", None, None,
            "team_1", None, "team_1", "team_1", None, "team_1",
        ],
        "match_team_player_possession_id": [
            "P", None, "P", "Q", None, None,
            "P", None, "R", "R", None, "C",
        ],
        "possession_event_type": ["PA"] * 12,
        "successful_pass_or_cross": [
            True, None, True, True, None, None,
            False, None, False, True, None, False,
        ],
    }).collect()
    incoming = source.reverse() if reverse else source
    input_path = tmp_path / "1.parquet"
    incoming.write_parquet(input_path)

    paths = possessions_load(
        input_path, "frames.parquet", output_dir=tmp_path / "analysis",
        frame_rate={1: 25.0},
    )

    assert len(paths) == 3
    assert all(path.is_file() for path in paths)
    result = pl.read_parquet(paths[0])
    assert result.columns == list(FRAME_LEVEL_ORDER)
    assert result.height == 13
    assert result.schema[POSSESSION_CONFLICT_COLUMN] == pl.Boolean
    assert result[POSSESSION_CONFLICT_COLUMN].sum() == 3
    assert result[POSSESSION_CONFLICT_COLUMN].null_count() == 0
    synthetic = result.filter("is_synthetic_pass_end")
    assert synthetic.select(
        "framenum", "dev_match_team_player_possession_id",
        POSSESSION_CONFLICT_COLUMN,
    ).rows() == [(10, "R", False)]
    originals = result.filter(~pl.col("is_synthetic_pass_end"))
    source_columns = [
        "framenum", "match_team_possession_id",
        "match_team_player_possession_id", "player_id",
    ]
    assert_frame_equal(
        originals.select(source_columns).sort("player_id"),
        source.select(source_columns).sort("player_id"),
    )
    assert originals.sort("player_id")[
        "dev_match_team_player_possession_id"
    ].to_list() == [
        "P", "P", "P", "Q", None, None,
        "P", None, "R", "R", "R", "C",
    ]


def test_team_boundary_stops_delivery_in_the_transform_pipeline() -> None:
    """Stop a passer before another team's unannotated player frames.

    Input has six frames: successful P in team 1, an unknown gap, team 2
    beginning before player Q is known, and a trailing unknown player.
    Expect six source rows with derived P/P/null/null/Q/null and no
    synthetic endpoints. Team 2's frames must not inherit P. Direction,
    interpolation, and movement columns remain present. This exercises
    the real transform chain and catches a boundary guard applied only
    in direct helper calls or an endpoint fabricated after the stop.
    """
    frames = _tracking_frames({
        "game_id": [1] * 6,
        "framenum": [1, 2, 3, 4, 5, 6],
        "match_team_possession_id": [
            "team_1", None, "team_2", None, "team_2", "team_2",
        ],
        "match_team_player_possession_id": [
            "P", None, None, None, "Q", None,
        ],
        "successful_pass_or_cross": [True, None, None, None, False, None],
    })

    result = transform_possessions(frames, frame_rate=25.0).collect()

    assert result.height == 6
    assert result["dev_match_team_player_possession_id"].to_list() == [
        "P", "P", None, None, "Q", None,
    ]
    assert result["is_synthetic_pass_end"].sum() == 0
    assert result["match_team_player_possession_id"].to_list() == [
        "P", None, None, None, "Q", None,
    ]
    assert {"attacking_team_direction", "ball_speed", "balls_smooth"} <= (
        set(result.columns)
    )


@pytest.mark.parametrize(
    ("completed", "interior_annotated", "expect_endpoint"),
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_sparse_initial_touch_end_marker_keeps_pass_with_receiver(
    completed: bool,
    interior_annotated: bool,
    expect_endpoint: bool,
) -> None:
    """Use interval timing to ignore a repeated touch for inference.

    Nine integrated frames contain a continuous initial-touch interval
    and a sparse interval whose end overlaps a completed pass. Expect
    nine original rows with unchanged source IDs and game metadata.
    A completed pass next to an isolated end marker gets one synthetic
    endpoint at the same-team reception. With an unsuccessful pass or
    an interior label, the end frame retains its original owner. This
    exercises filling, propagation, and endpoint creation, and catches
    either a stale boundary or a blanket mask of interval ends.
    """
    continuous = {"start_frame": 1, "end_frame": 3}
    sparse = {"start_frame": 10, "end_frame": 13}
    frames = _tracking_frames({
        "game_id": [1] * 9,
        "framenum": [1, 2, 3, 10, 11, 12, 13, 14, 15],
        "game_event_id": [
            6, 6, 6, 7, 7 if interior_annotated else None, 8, 7, None, 9,
        ],
        "game_event": [
            continuous, continuous, continuous, sparse,
            sparse if interior_annotated else None, None, sparse, None,
            None,
        ],
        "possession_event_id": [None] * 5 + [80, None, None, None],
        "possession_event_type": [
            "IT", "IT", "IT", "IT", "IT" if interior_annotated else None,
            "PA", "IT", None, "IT",
        ],
        "match_team_possession_id": [
            "team_1", "team_1", "team_1", "team_2",
            "team_2" if interior_annotated else None, "team_1", "team_2",
            None, "team_1",
        ],
        "match_team_player_possession_id": [
            "earlier", "earlier", "earlier", "other",
            "other" if interior_annotated else None, "passer", "other",
            None, "receiver",
        ],
        "successful_pass_or_cross": [None] * 5 + [
            completed, None, None, None,
        ],
    })

    result = transform_possessions(frames, frame_rate=25.0).collect()
    originals = result.filter(~pl.col("is_synthetic_pass_end"))
    synthetic = result.filter("is_synthetic_pass_end")
    source_columns = [
        "framenum", "game_event_id", "game_event", "possession_event_id",
        "possession_event_type", "match_team_possession_id",
        "match_team_player_possession_id",
    ]
    assert_frame_equal(
        originals.select(source_columns),
        frames.select(source_columns).collect(),
    )
    assert originals.select(
        "dev_match_team_possession_id", "dev_match_team_player_possession_id",
    ).rows() == [
        ("team_1", "earlier"),
        ("team_1", "earlier"),
        ("team_1", "earlier"),
        ("team_2", "other"),
        ("team_2", "other") if interior_annotated else (None, None),
        ("team_1", "passer"),
        ("team_1", "passer") if expect_endpoint else ("team_2", "other"),
        ("team_1", "passer") if expect_endpoint else (None, None),
        ("team_1", "receiver"),
    ]
    assert synthetic.select(
        "framenum", "dev_match_team_player_possession_id",
    ).rows() == ([(15, "passer")] if expect_endpoint else [])


@pytest.mark.parametrize(
    ("passer_team", "receiver_team", "endpoint_count"),
    [
        ("team_1", "team_2", 0),
        ("team_1", "team_1", 1),
        (None, "team_1", 1),
        ("team_1", None, 1),
    ],
)
def test_immediate_pass_endpoint_respects_known_team_change(
    passer_team: str | None,
    receiver_team: str | None,
    endpoint_count: int,
) -> None:
    """Block a cross-team endpoint while retaining both source frames.

    The input has a successful passer followed immediately by a new
    player. Expect the two original rows and one synthetic row when the
    teams agree or a team ID is missing. Expect no synthetic row across
    a known change, even though propagation sees no gap to stop. This
    catches an endpoint rule that checks only player possession.
    """
    frames = _tracking_frames({
        "game_id": [1, 1],
        "framenum": [1, 2],
        "match_team_possession_id": [passer_team, receiver_team],
        "match_team_player_possession_id": ["passer", "next_player"],
        "successful_pass_or_cross": [True, None],
    })

    result = transform_possessions(frames, frame_rate=25.0).collect()

    assert result.filter("is_synthetic_pass_end").height == endpoint_count
    assert result.filter(~pl.col("is_synthetic_pass_end")).select(
        "framenum", "dev_match_team_player_possession_id",
    ).rows() == [(1, "passer"), (2, "next_player")]
