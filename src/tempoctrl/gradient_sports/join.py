"""Join Gradient Sports tracking and event data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from tempoctrl.gradient_sports.event_eligibility import (
    EVENT_FLAG_COLUMNS,
    attach_tracking_eligibility,
)

JOIN_KEYS = ("game_id", "game_event_id", "possession_event_id")
JOIN_ISSUES_DIR = Path("data/investigate/join_issues")
JOIN_KEY_COUNT_COLUMN = "join_key_count"

# FIXME:
KEEP_EVENT_COLUMNS = (
    *JOIN_KEYS,
    "formattedgameclock",
    "match_team_possession_id",
    "match_team_player_possession_id",
    "team_possession_start",
    "player_id",
    "team_id",
    "setpiecetype",
    "event_number",
    "game_event_type",
    "possession_event_type",
    "successful_pass_or_cross",
    *EVENT_FLAG_COLUMNS,
)


def _save_duplicate_event_join_rows(
    df_events: pl.LazyFrame,
    match_id: int | str,
) -> Path | None:
    """Save event rows that violate the many-to-one join requirement."""
    duplicate_rows = (
        df_events.with_columns(
            pl.len().over(JOIN_KEYS).alias(JOIN_KEY_COUNT_COLUMN)
        )
        .filter(pl.col(JOIN_KEY_COUNT_COLUMN) > 1)
        .collect()
    )
    if duplicate_rows.is_empty():
        return None

    JOIN_ISSUES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = JOIN_ISSUES_DIR / f"{match_id}_duplicate_event_rows.parquet"
    duplicate_rows.write_parquet(output_path, compression="zstd")
    return output_path


def _scan_processed_match(
    match_id: int | str,
    dataset_name: str,
) -> pl.LazyFrame:
    """Validate and lazily scan one processed match file."""
    data_path = Path(
        f"data/processed/gradient_sports/{dataset_name}/{match_id}.parquet"
    )

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Processed {dataset_name} file does not exist: {data_path}"
        )

    return pl.scan_parquet(data_path)


def scan_events(match_id: int | str) -> pl.LazyFrame:
    """Lazily scan processed event data for one match."""
    return _scan_processed_match(match_id, "events")


def scan_tracking(match_id: int | str) -> pl.LazyFrame:
    """Lazily scan processed tracking data for one match."""
    return _scan_processed_match(match_id, "tracking")


def possession_join(match_id: int | str) -> pl.LazyFrame:
    """Attach processed event data to every matching tracking frame.

    Keep all tracking rows and join on ``game_id``, ``game_event_id``,
    and ``possession_event_id``. Event join keys are cast to tracking
    dtypes because the event dataset is substantially smaller. Reject
    fractional/non-finite floating IDs before casting; allow nulls and
    whole-number floats. Validation stays inside the lazy event query.
    Check normalized event-key uniqueness before returning the join;
    tracking rows are read only when the returned query is executed.
    """
    df_events = scan_events(match_id).select(KEEP_EVENT_COLUMNS)
    # df_events = df_events.(
    #     *DROP_COLUMNS
    # )

    df_tracking = scan_tracking(match_id)

    tracking_schema = df_tracking.collect_schema()
    event_schema = df_events.collect_schema()
    event_key_casts = []
    for column_name in JOIN_KEYS:
        value = pl.col(column_name)
        if event_schema[column_name].is_float():
            valid = value.is_null() | (
                value.is_finite() & (value == value.floor())
            )
            value = (
                pl.when(valid).then(value).otherwise(float("nan"))
                .cast(pl.Int64, strict=True)
            )
        event_key_casts.append(
            value.cast(tracking_schema[column_name], strict=True)
            .alias(column_name)
        )
    df_events = df_events.with_columns(event_key_casts)

    has_duplicate_keys = df_events.select(
        pl.struct(JOIN_KEYS).is_duplicated().any()
    ).collect().item()
    if has_duplicate_keys:
        error = pl.exceptions.ComputeError(
            "Event join keys did not fulfill m:1 validation"
        )
        try:
            _save_duplicate_event_join_rows(df_events, match_id)
        except Exception as diagnostic_error:
            error.add_note(
                "Could not save join-validation diagnostics for "
                f"match {match_id}: {diagnostic_error}"
            )
        raise error

    joined = df_tracking.join(
        df_events,
        on=JOIN_KEYS,
        how="left",
        suffix="_event",
        coalesce=True,
        nulls_equal=True,
        validate="m:1",
    )
    return attach_tracking_eligibility(joined, df_events)


def possession_load(
    match_id: int | str,
    overwrite: bool = False,
) -> Path:
    """Publish integrated data through a validated temporary Parquet.

    Reuse existing files when overwrite=False. Otherwise finish writing
    and validate the temporary schema before atomic replacement on the
    same filesystem. Handled write, validation, or replacement failures
    preserve previous output and remove temporary files.
    """
    output_path = Path(f"data/integrated/gradient_sports/{match_id}.parquet")

    if output_path.is_file() and not overwrite:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = possession_join(match_id)
    with TemporaryDirectory(
        dir=output_path.parent, prefix=f".{output_path.stem}-"
    ) as temporary_dir:
        temporary_path = Path(temporary_dir) / output_path.name
        df_out.sink_parquet(temporary_path, compression="zstd")
        written_schema = pl.scan_parquet(temporary_path).collect_schema()
        if written_schema != df_out.collect_schema():
            raise ValueError(
                f"Integrated output schema mismatch: {output_path}"
            )
        temporary_path.replace(output_path)
    return output_path
