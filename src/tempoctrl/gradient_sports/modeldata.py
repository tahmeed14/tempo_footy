"""Build the dataset used for Bayesian modeling."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl

EVENTS_PATH = Path("data/processed/gradient_sports/events")
PLAYER_POSSESSIONS_PATH = Path("data/analysis/player_possessions.parquet")
POSSESSION_LOOKUP_PATH = Path(
    "data/curated/gradient_sports/possession_lookup/"
    "match_possession_lookup.parquet"
)
MODELDATA_PATH = Path("data/analysis/modeldata_v0.parquet")

EVENT_FEATURES = (
    "event_number",
    "formattedgameclock",
    "player_id",
    "playername",
    "team_id",
    "teamname",
    "game_state_goal_diff",
    "setpiecetype",
    "first_touch_ballheight",
    "first_touch_bodypart",
    "first_touch_defender_pressure_type",
    "defender_num_challenges",
    "game_id",
    "game_period",
    "match_team_possession_id",
    "match_team_player_possession_id",
)

POSSESSION_COLUMNS = (
    "game_id",
    "match_team_possession_id",
    "match_team_player_possession_id",
    "player_possession_sequence_number",
    "elapsed_seconds_team_possession",
    "ball_speed_tempo_player",
    "total_ball_displacement",
    "elapsed_frames",
    "starting_pitch_third",
)

EVENT_JOIN_KEYS = (
    "game_id",
    "match_team_possession_id",
    "match_team_player_possession_id",
)

POSSESSION_LOOKUP_JOIN_KEY = "match_team_player_possession_id"

LOOKUP_IDENTITY_COLUMNS = (
    "player_id",
    "playername",
    "teamname",
    "team_id",
)


def validate_possession_ids(
    frame: pl.LazyFrame,
    *,
    dataset: str,
) -> None:
    """Reject possession IDs assigned conflicting ownership identities.

    Within a game, each player-possession ID belongs to at most one
    team possession, player, and team. Each team-possession ID belongs
    to at most one team. Ignore unknown attributes and incomplete keys.
    Repeated agreeing event rows are valid. Sample offending IDs in
    errors without materializing tracking or unrelated metadata columns.
    """
    schema = frame.collect_schema()
    mappings = (
        (("game_id", POSSESSION_LOOKUP_JOIN_KEY),
         ("match_team_possession_id", "player_id", "team_id")),
        (("game_id", "match_team_possession_id"), ("team_id",)),
    )
    for keys, candidates in mappings:
        if not all(key in schema for key in keys):
            continue
        attributes = [column for column in candidates if column in schema]
        if not attributes:
            continue
        versions = [f"__identity_versions_{index}" for index in range(
            len(attributes)
        )]
        conflicts = frame.filter(pl.all_horizontal(
            pl.col(key).is_not_null() for key in keys
        )).group_by(keys).agg(
            pl.col(column).drop_nulls().n_unique().alias(alias)
            for column, alias in zip(attributes, versions)
        ).filter(pl.any_horizontal(
            pl.col(alias) > 1 for alias in versions
        )).select(keys).limit(5).collect()
        if conflicts.height:
            raise ValueError(
                f"Conflicting possession IDs in {dataset}: one ID has "
                f"multiple ownership identities. Examples: "
                f"{conflicts.to_dicts()}. Rebuild dependent datasets "
                "from a consistent event/lookup version."
            )


def _require_metadata_matches(
    joined: pl.LazyFrame,
    *,
    keys: tuple[str, ...],
    marker: str,
    dataset: str,
) -> None:
    """Reject missing records for complete keys, allowing null attributes."""
    unmatched = joined.filter(
        pl.all_horizontal(pl.col(key).is_not_null() for key in keys)
        & pl.col(marker).is_null()
    ).select(keys).unique().limit(5).collect()
    if unmatched.height:
        raise ValueError(
            f"Unexpected unmatched {dataset} metadata for possession IDs. "
            f"Examples: {unmatched.to_dicts()}. Rebuild integrated, "
            "possession, event, and lookup datasets from a consistent "
            "version. For an intentional partial-data audit, explicitly "
            "set allow_unmatched_metadata=True."
        )


def _validate_shared_identities(
    left: pl.LazyFrame,
    right: pl.LazyFrame,
    *,
    keys: tuple[str, ...],
    dataset: str,
) -> None:
    """Reject known player/team identities that disagree across sources."""
    left_schema = left.collect_schema()
    right_schema = right.collect_schema()
    shared = [
        field for field in ("player_id", "team_id")
        if field in left_schema and field in right_schema
    ]
    if not shared:
        return
    expected = {field: f"__expected_{field}" for field in shared}
    paired = left.select(*keys, *shared).join(
        right.select(*keys, *shared).rename(expected),
        on=keys, how="inner", validate="1:1",
    )
    conflicts = paired.filter(pl.any_horizontal(
        pl.col(field).is_not_null()
        & pl.col(expected[field]).is_not_null()
        & (pl.col(field) != pl.col(expected[field]))
        for field in shared
    )).limit(5).collect()
    if conflicts.height:
        raise ValueError(
            f"Conflicting possession IDs between base records and {dataset} "
            f"metadata: player/team identities disagree. Examples: "
            f"{conflicts.to_dicts()}. Rebuild dependent datasets together."
        )


def _join_metadata(
    left: pl.LazyFrame,
    right: pl.LazyFrame,
    *,
    keys: tuple[str, ...],
    dataset: str,
    allow_unmatched_metadata: bool,
) -> pl.LazyFrame:
    """Preserve left rows and validate coverage using record presence."""
    marker = f"__modeldata_{dataset}_record_present"
    if marker in left.collect_schema() or marker in right.collect_schema():
        raise ValueError(
            f"Reserved model-data column already exists: {marker}"
        )
    joined = left.join(
        right.with_columns(pl.lit(True).alias(marker)),
        on=keys, how="left", validate="1:1", maintain_order="left",
    )
    if not allow_unmatched_metadata:
        _require_metadata_matches(
            joined, keys=keys, marker=marker, dataset=dataset,
        )
    return joined.drop(marker)


def prepare_events(df_events: pl.LazyFrame) -> pl.LazyFrame:
    """Validate ownership, then select one event per game/player possession.

    Validate before collapsing repeated event rows so contradictory
    team/player identities cannot be hidden by first-row selection.
    """
    validate_possession_ids(df_events, dataset="event data")
    return (
        df_events.select(EVENT_FEATURES)
        .sort(("game_id", "event_number"), nulls_last=True)
        .unique(
            subset=["game_id", POSSESSION_LOOKUP_JOIN_KEY],
            keep="first",
            maintain_order=True,
        )
    )


def join_event_features(
    df_player_possessions: pl.LazyFrame,
    df_events: pl.LazyFrame,
    *,
    allow_unmatched_metadata: bool = False,
) -> pl.LazyFrame:
    """Join event records with strict ownership and match validation.

    Complete possession keys must match an event record by default.
    Incomplete keys remain unmatched. Null attributes in matched records
    are retained. An explicit audit override allows missing records but
    never bypasses ownership or one-to-one cardinality checks.
    """
    validate_possession_ids(df_player_possessions, dataset="possession data")
    validate_possession_ids(df_events, dataset="event data")
    _validate_shared_identities(
        df_player_possessions, df_events,
        keys=EVENT_JOIN_KEYS, dataset="event",
    )
    return _join_metadata(
        df_player_possessions, df_events, keys=EVENT_JOIN_KEYS,
        dataset="event", allow_unmatched_metadata=allow_unmatched_metadata,
    )


def join_possession_lookup(
    df_model: pl.LazyFrame,
    df_possession_lookup: pl.LazyFrame,
    *,
    allow_unmatched_metadata: bool = False,
) -> pl.LazyFrame:
    """Check lookup ownership and coverage, retaining event identity fields."""
    validate_possession_ids(df_possession_lookup, dataset="possession lookup")
    _validate_shared_identities(
        df_model, df_possession_lookup,
        keys=(POSSESSION_LOOKUP_JOIN_KEY, "game_id"), dataset="lookup",
    )
    lookup_schema = df_possession_lookup.collect_schema()
    df_possession_lookup = df_possession_lookup.drop(
        column for column in LOOKUP_IDENTITY_COLUMNS if column in lookup_schema
    )
    return _join_metadata(
        df_model, df_possession_lookup,
        keys=(POSSESSION_LOOKUP_JOIN_KEY, "game_id"), dataset="lookup",
        allow_unmatched_metadata=allow_unmatched_metadata,
    )


def build_modeldata(
    df_player_possessions: pl.LazyFrame,
    df_events: pl.LazyFrame,
    df_possession_lookup: pl.LazyFrame,
    *,
    allow_unmatched_metadata: bool = False,
) -> pl.LazyFrame:
    """Build model inputs, rejecting conflicting IDs and unmatched records.

    Pass allow_unmatched_metadata=True only for intentionally partial
    audit inputs. Production uses strict coverage checks by default.
    """
    return join_event_features(
        df_player_possessions, df_events,
        allow_unmatched_metadata=allow_unmatched_metadata,
    ).pipe(
        join_possession_lookup, df_possession_lookup,
        allow_unmatched_metadata=allow_unmatched_metadata,
    )


def load_modeldata(
    events_path: str | Path | Sequence[str | Path] = EVENTS_PATH,
    player_possessions_path: str | Path = PLAYER_POSSESSIONS_PATH,
    possession_lookup_path: str | Path = POSSESSION_LOOKUP_PATH,
    output_path: str | Path = MODELDATA_PATH,
) -> Path:
    """Build model data with strict ID and metadata match validation.

    Validation completes before writing, preserving an existing output
    when stale possession IDs or conflicting metadata are rejected.
    """
    output_path = Path(output_path)
    df_events = pl.scan_parquet(events_path).pipe(prepare_events)
    df_player_possessions = pl.scan_parquet(player_possessions_path).select(
        POSSESSION_COLUMNS
    )
    df_possession_lookup = pl.scan_parquet(possession_lookup_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_modeldata(
        df_player_possessions,
        df_events,
        df_possession_lookup,
    ).sink_parquet(output_path, compression="zstd")
    return output_path
