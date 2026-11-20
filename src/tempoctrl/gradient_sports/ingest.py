"""Ingest processed Gradient Sports data."""

import bz2
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

RAW_EVENTS_DIRECTORY = Path("data/raw/gradient_sports/events")
RAW_TRACKING_DIRECTORY = Path("data/raw/gradient_sports/tracking")


def discover_tracking_files(
    input_dir: str | Path = RAW_TRACKING_DIRECTORY,
) -> tuple[tuple[int, Path], ...]:
    """Discover regular tracking files with distinct numeric match IDs.

    Inspect immediate .jsonl.bz2 files without reading their contents.
    Ignore directories and return paths ordered by numeric match ID.
    Raise FileNotFoundError for an invalid directory or no input files.
    Raise ValueError for nonnumeric names or duplicate numeric IDs,
    including aliases such as 1.jsonl.bz2 and 01.jsonl.bz2.
    """
    input_directory = Path(input_dir)
    if not input_directory.is_dir():
        raise FileNotFoundError(
            f"Raw tracking directory does not exist: {input_directory}"
        )
    tracking_files = sorted(
        path for path in input_directory.glob("*.jsonl.bz2")
        if path.is_file()
    )
    if not tracking_files:
        raise FileNotFoundError(
            f"No raw tracking JSONL.BZ2 files found in: {input_directory}"
        )

    discovered_files: list[tuple[int, Path]] = []
    paths_by_match_id: dict[int, Path] = {}
    for tracking_path in tracking_files:
        match_id_text = tracking_path.name.removesuffix(".jsonl.bz2")
        try:
            match_id = int(match_id_text)
        except ValueError as error:
            raise ValueError(
                "Raw tracking filenames must be numeric match IDs: "
                f"{tracking_path.name}"
            ) from error
        if match_id in paths_by_match_id:
            raise ValueError(
                f"Duplicate raw tracking match ID {match_id}: "
                f"{paths_by_match_id[match_id]} and {tracking_path}"
            )
        paths_by_match_id[match_id] = tracking_path
        discovered_files.append((match_id, tracking_path))

    return tuple(sorted(discovered_files))


def discover_event_files(
    input_dir: str | Path = RAW_EVENTS_DIRECTORY,
) -> tuple[tuple[int, Path], ...]:
    """Discover regular JSON files with distinct numeric match IDs.

    Raise ValueError when multiple filenames resolve to the same ID.
    """
    input_directory = Path(input_dir)
    if not input_directory.is_dir():
        raise FileNotFoundError(
            f"Raw event directory does not exist: {input_directory}"
        )

    event_files = sorted(
        path for path in input_directory.glob("*.json") if path.is_file()
    )
    if not event_files:
        raise FileNotFoundError(
            f"No raw event JSON files found in: {input_directory}"
        )

    discovered_files: list[tuple[int, Path]] = []
    paths_by_match_id: dict[int, Path] = {}
    for event_path in event_files:
        try:
            match_id = int(event_path.stem)
        except ValueError as error:
            raise ValueError(
                "Raw event filenames must be numeric match IDs: "
                f"{event_path.name}"
            ) from error
        if match_id in paths_by_match_id:
            raise ValueError(
                f"Duplicate raw event match ID {match_id}: "
                f"{paths_by_match_id[match_id]} and {event_path}"
            )
        paths_by_match_id[match_id] = event_path
        discovered_files.append((match_id, event_path))

    return tuple(sorted(discovered_files))


def resolve_event_paths(
    match_id: int | str,
    raw_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve event paths and reject conflicting numeric source names.

    Custom nonnumeric filenames are allowed; their content is validated
    when staging. Numeric filenames must identify the requested match.
    """
    resolved_raw_path = (
        Path(raw_path)
        if raw_path is not None
        else RAW_EVENTS_DIRECTORY / f"{match_id}.json"
    )
    staged_path = Path(
        f"data/staged/gradient_sports/events/{match_id}.parquet"
    )
    try:
        filename_id = int(resolved_raw_path.stem)
    except ValueError:
        pass
    else:
        if filename_id != int(match_id):
            raise ValueError(
                f"Raw event filename match ID mismatch: expected {match_id}, "
                f"found {filename_id} in {resolved_raw_path}"
            )
    return resolved_raw_path, staged_path


def _validate_event_match_id(
    df_events: pl.LazyFrame,
    match_id: int | str,
    source_path: Path,
) -> None:
    """Require every source row to identify the requested numeric match.

    Read only gameId from cached Parquet.
    Accept integer IDs or canonical numeric strings.
    Reject missing, null, empty, or mixed IDs.
    """
    expected_id = int(match_id)
    schema = df_events.collect_schema()
    if "gameId" not in schema:
        raise ValueError(f"Event data is missing gameId: {source_path}")
    if not (schema["gameId"].is_integer() or schema["gameId"] == pl.String):
        raise ValueError(f"Event data has invalid gameId dtype: {source_path}")
    game_ids = (
        df_events.select("gameId").unique().collect().get_column("gameId")
    )
    if (
        game_ids.len() != 1
        or game_ids.null_count() > 0
        or str(game_ids.item()) != str(expected_id)
    ):
        raise ValueError(
            f"Event match ID mismatch in {source_path}: "
            f"expected {expected_id}, found {game_ids.to_list()}"
        )


def event_stage_is_current(
    match_id: int | str,
    overwrite: bool = False,
    *,
    raw_path: str | Path | None = None,
) -> bool:
    """Reuse a stage only when its source and match identity agree.

    Require matching source path, modification time, and byte size in
    the Parquet metadata. Missing metadata, unreadable cached data, or
    invalid match IDs require restaging. Conflicting numeric source
    filenames raise ValueError.
    """
    resolved_raw_path, staged_path = resolve_event_paths(match_id, raw_path)
    if not resolved_raw_path.is_file():
        raise FileNotFoundError(
            f"Raw event file not found: {resolved_raw_path}"
        )

    is_current = (
        staged_path.is_file()
        and staged_path.stat().st_mtime >= resolved_raw_path.stat().st_mtime
        and not overwrite
    )
    if not is_current:
        return False
    expected_metadata = _event_source_metadata(resolved_raw_path)
    try:
        cached_metadata = pl.read_parquet_metadata(staged_path)
        if any(
            cached_metadata.get(key) != value
            for key, value in expected_metadata.items()
        ):
            return False
        _validate_event_match_id(
            pl.scan_parquet(staged_path), match_id, staged_path
        )
    except (OSError, pl.exceptions.PolarsError, ValueError):
        return False
    return True


def _event_source_metadata(raw_path: Path) -> dict[str, str]:
    """Describe the source used to create one event stage.

    Keep provenance in the Parquet footer without adding data columns
    or sidecar files. Resolve paths so equivalent path spellings agree.
    """
    source_stat = raw_path.stat()
    return {
        "tempoctrl.event_stage.version": "1",
        "tempoctrl.event_stage.source_path": str(raw_path.resolve()),
        "tempoctrl.event_stage.source_mtime_ns": str(source_stat.st_mtime_ns),
        "tempoctrl.event_stage.source_size": str(source_stat.st_size),
    }


def stage_events(
    match_id: int | str,
    overwrite: bool = False,
    *,
    raw_path: str | Path | None = None,
) -> Path:
    """Stage raw event JSON as Parquet without adding derived columns.

    With overwrite=False, create missing stages and replace stale or
    invalid stages. Reuse a current stage only when its recorded source
    path, modification time, and size still match the requested source.
    With overwrite=True, always restage.

    Read the full JSON schema and preserve nested values and row order.
    Validate gameId against the requested match before writing.
    Invalid cached match IDs trigger restaging. Numeric source filenames
    must also agree with the requested ID.

    Write and validate a temporary Parquet before replacing the stage.
    Failed writes preserve the old stage and clean up temporary files.
    Legacy stages without source metadata are rebuilt once.

    Args:
        match_id: Match identifier used for the staged filename.
        overwrite: Force restaging even when the staged file is current.
        raw_path: Optional source path instead of the default raw path.

    Returns:
        The path of the reused or newly written staged Parquet file.

    Raises:
        ValueError: If filenames or gameId values disagree with the
            requested match, or source IDs are missing or invalid.

    """
    resolved_raw_path, staged_path = resolve_event_paths(match_id, raw_path)
    if event_stage_is_current(
        match_id,
        overwrite,
        raw_path=resolved_raw_path,
    ):
        return staged_path

    source_metadata = _event_source_metadata(resolved_raw_path)
    df = pl.read_json(resolved_raw_path, infer_schema_length=None)
    _validate_event_match_id(df.lazy(), match_id, resolved_raw_path)
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=staged_path.parent, prefix=f".{staged_path.stem}-"
    ) as temporary_dir:
        temporary_path = Path(temporary_dir) / staged_path.name
        df.write_parquet(
            temporary_path, compression="zstd", metadata=source_metadata
        )
        _validate_event_match_id(
            pl.scan_parquet(temporary_path), match_id, temporary_path
        )
        temporary_path.replace(staged_path)
    return staged_path


def scan_events(
    df_path: str | Path | Sequence[str | Path],
) -> pl.LazyFrame:
    """Scan selected staged events and add one-based event numbers.

    Number rows within each ``gameId`` across the combined input,
    including directory and wildcard scans or a single combined file.
    A single scan without ``gameId`` retains global row numbering.
    Preserve supplied file order and source row order within each file.
    Combine differing source schemas by name and fill absent fields with
    nulls, promoting compatible dtypes when needed.

    Args:
        df_path: A staged Parquet file, directory, wildcard pattern, or
            sequence of selected paths.

    Returns:
        A lazy query with a leading UInt32 ``event_number`` column.

    Raises:
        ValueError: If no paths are supplied or a multi-file input lacks
            the ``gameId`` column required for per-match numbering.

    """
    paths = [df_path] if isinstance(df_path, (str, Path)) else list(df_path)
    if not paths:
        raise ValueError("At least one staged event Parquet path is required.")

    scans = [pl.scan_parquet(path) for path in paths]
    for path, scan in zip(paths, scans, strict=True):
        if "gameId" not in scan.collect_schema():
            if len(scans) == 1:
                return scan.with_row_index("event_number", offset=1)
            raise ValueError(f"Staged event file is missing gameId: {path}")

    return pl.concat(scans, how="diagonal_relaxed").select(
        pl.int_range(1, pl.len() + 1, dtype=pl.UInt32)
        .over("gameId")
        .alias("event_number"),
        pl.all(),
    )


def resolve_tracking_paths(
    match_id: int | str,
    raw_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve tracking paths and reject conflicting numeric filenames.

    Nonnumeric custom filenames are allowed; staging validates content.
    """
    resolved_raw_path = (
        Path(raw_path)
        if raw_path is not None
        else Path(f"data/raw/gradient_sports/tracking/{match_id}.jsonl.bz2")
    )
    staged_path = Path(
        f"data/staged/gradient_sports/tracking/{match_id}.parquet"
    )
    try:
        filename_id = int(resolved_raw_path.name.removesuffix(".jsonl.bz2"))
    except ValueError:
        pass
    else:
        if filename_id != int(match_id):
            raise ValueError(
                "Raw tracking filename match ID mismatch: "
                f"expected {match_id}, "
                f"found {filename_id} in {resolved_raw_path}"
            )
    return resolved_raw_path, staged_path


def _validate_tracking_match_id(
    df_tracking: pl.LazyFrame,
    match_id: int | str,
    source_path: Path,
) -> None:
    """Require known tracking IDs to identify the requested match.

    Allow null rows and integer, whole-number float, or canonical String
    IDs. Require at least one known ID, preserving source values/dtypes.
    """
    expected_id = int(match_id)
    schema = df_tracking.collect_schema()
    if "gameRefId" not in schema:
        raise ValueError(f"Tracking data is missing gameRefId: {source_path}")
    dtype = schema["gameRefId"]
    if not (dtype.is_integer() or dtype.is_float() or dtype == pl.String):
        raise ValueError(f"Invalid tracking gameRefId dtype in {source_path}")
    known_ids = (
        df_tracking.select(pl.col("gameRefId").drop_nulls().unique())
        .collect().get_column("gameRefId").to_list()
    )
    expected_value = str(expected_id) if dtype == pl.String else expected_id
    if len(known_ids) != 1 or known_ids[0] != expected_value:
        raise ValueError(
            f"Tracking match ID mismatch: expected {expected_id}, "
            f"found {known_ids} in {source_path}"
        )


def _tracking_source_metadata(raw_path: Path) -> dict[str, str]:
    """Record tracking source provenance in Parquet metadata."""
    source_stat = raw_path.stat()
    return {
        "tempoctrl.tracking_stage.version": "1",
        "tempoctrl.tracking_stage.source_path": str(raw_path.resolve()),
        "tempoctrl.tracking_stage.source_mtime_ns": str(
            source_stat.st_mtime_ns
        ),
        "tempoctrl.tracking_stage.source_size": str(source_stat.st_size),
    }


def tracking_stage_is_current(
    match_id: int | str,
    overwrite: bool = False,
    *,
    raw_path: str | Path | None = None,
) -> bool:
    """Reuse a stage only when source provenance and match IDs agree.

    Missing provenance, changed source path/time/size, unreadable cached
    data, or invalid match identity require restaging.
    """
    resolved_raw_path, staged_path = resolve_tracking_paths(
        match_id,
        raw_path,
    )
    if not resolved_raw_path.is_file():
        raise FileNotFoundError(
            f"Raw tracking file not found: {resolved_raw_path}"
        )

    is_current = (
        staged_path.is_file()
        and staged_path.stat().st_mtime >= resolved_raw_path.stat().st_mtime
        and not overwrite
    )
    if not is_current:
        return False
    expected_metadata = _tracking_source_metadata(resolved_raw_path)
    try:
        cached_metadata = pl.read_parquet_metadata(staged_path)
        if any(
            cached_metadata.get(key) != value
            for key, value in expected_metadata.items()
        ):
            return False
        _validate_tracking_match_id(
            pl.scan_parquet(staged_path), match_id, staged_path
        )
    except (OSError, pl.exceptions.PolarsError, ValueError):
        return False
    return True


def stage_tracking(
    match_id: int | str,
    overwrite: bool = False,
    *,
    raw_path: str | Path | None = None,
) -> Path:
    """Stage tracking after validating known gameRefId values.

    Allow null rows and whole-number Float64 IDs used by the provider.
    Reject conflicting numeric filenames and invalid source match IDs
    before writing. Cached stages with wrong IDs require restaging.
    Reuse stages only when their recorded resolved source path,
    modification time, and byte size agree. Unreadable caches and legacy
    stages without provenance are rebuilt. With overwrite=True, always
    restage. Missing stages are created even with overwrite=False.
    Write to a temporary file on the destination filesystem and validate
    its match identity before atomically replacing the public stage.
    Handled write or replacement failures preserve any previous stage
    and remove temporary files.
    """
    resolved_raw_path, staged_path = resolve_tracking_paths(
        match_id,
        raw_path,
    )

    if tracking_stage_is_current(
        match_id,
        overwrite,
        raw_path=resolved_raw_path,
    ):
        return staged_path

    source_metadata = _tracking_source_metadata(resolved_raw_path)
    with bz2.open(resolved_raw_path, "rb") as file:
        df_tracking = pl.scan_ndjson(
            file,
            infer_schema_length=10_000,
        )
        _validate_tracking_match_id(df_tracking, match_id, resolved_raw_path)
        staged_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            dir=staged_path.parent, prefix=f".{staged_path.stem}-"
        ) as temporary_dir:
            temporary_path = Path(temporary_dir) / staged_path.name
            df_tracking.sink_parquet(temporary_path, metadata=source_metadata)
            _validate_tracking_match_id(
                pl.scan_parquet(temporary_path), match_id, temporary_path
            )
            temporary_path.replace(staged_path)

    return staged_path


def scan_tracking(df_path: str | Path) -> pl.LazyFrame:
    """Lazily scan a staged tracking Parquet file.

    Args:
        df_path: Path returned by ``stage_tracking``.

    Returns:
        A lazy tracking-data query for downstream transformations.

    """
    return pl.scan_parquet(df_path)


def scan_processed_files(
    df_path: str | Path | Sequence[str | Path],
    columns: tuple[str, ...] | None = None,
) -> pl.LazyFrame:
    """Lazily scan one Parquet file or every file in a directory.

    Directory discovery includes only immediate regular Parquet files.
    Reject repeated resolved paths, including relative-path and symlink
    aliases, before scanning. Distinct files retain all source rows.

    Args:
        df_path: One or more integrated match-level Parquet files, or a
            directory containing such files.
        columns: Optional columns to read from each file.

    Returns:
        One lazy query spanning the selected match files.

    Raises:
        FileNotFoundError: If the path or Parquet files do not exist.
        ValueError: If the selection contains repeated resolved paths.

    """
    if isinstance(df_path, (str, Path)):
        input_path = Path(df_path)
        if input_path.is_file():
            if input_path.suffix != ".parquet":
                raise ValueError(
                    f"Integrated input file must be Parquet: {input_path}"
                )
            parquet_files = [input_path]
        elif input_path.is_dir():
            parquet_files = sorted(
                path for path in input_path.glob("*.parquet")
                if path.is_file()
            )
        else:
            raise FileNotFoundError(
                f"Integrated data path does not exist: {input_path}"
            )
    else:
        parquet_files = sorted(Path(path) for path in df_path)
        if not parquet_files:
            raise ValueError(
                "At least one integrated Parquet file is required."
            )
        for parquet_path in parquet_files:
            if not parquet_path.is_file():
                raise FileNotFoundError(
                    f"Integrated data file does not exist: {parquet_path}"
                )
            if parquet_path.suffix != ".parquet":
                raise ValueError(
                    f"Integrated input file must be Parquet: {parquet_path}"
                )

    if not parquet_files:
        raise FileNotFoundError(
            f"No integrated Parquet files found in: {input_path}"
        )

    paths_by_resolved_path: dict[Path, Path] = {}
    for parquet_path in parquet_files:
        resolved_path = parquet_path.resolve()
        if resolved_path in paths_by_resolved_path:
            raise ValueError(
                "Duplicate processed Parquet input: "
                f"{paths_by_resolved_path[resolved_path]} and {parquet_path} "
                f"resolve to {resolved_path}"
            )
        paths_by_resolved_path[resolved_path] = parquet_path

    lf_out = pl.scan_parquet(parquet_files)

    if columns:
        return lf_out.select(columns)

    return lf_out
