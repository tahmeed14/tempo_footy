"""Build integrated event and tracking datasets."""

import logging
from pathlib import Path
from time import perf_counter

from tempoctrl.gradient_sports.join import possession_load
from tempoctrl.pipeline_runtime import format_pipeline_runtime

logger = logging.getLogger(__name__)
PIPELINE_DIVIDER = "=" * 72
PROCESSED_EVENTS_DIRECTORY = Path("data/processed/gradient_sports/events")
PROCESSED_TRACKING_DIRECTORY = Path("data/processed/gradient_sports/tracking")
OVERWRITE = True


def configure_logging() -> None:
    """Configure logging at the executable pipeline boundary."""
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _discover_processed_match_ids(
    input_dir: str | Path,
    dataset_name: str,
) -> set[int]:
    """Discover regular Parquets with distinct canonical numeric names.

    Reject duplicate numeric IDs and noncanonical spellings such as
    01.parquet because loaders resolve match 1 to 1.parquet.
    """
    input_directory = Path(input_dir)
    if not input_directory.is_dir():
        raise FileNotFoundError(
            f"Processed {dataset_name} directory does not exist: "
            f"{input_directory}"
        )

    parquet_files = sorted(
        path for path in input_directory.glob("*.parquet") if path.is_file()
    )
    if not parquet_files:
        raise FileNotFoundError(
            f"No processed {dataset_name} parquet files found in: "
            f"{input_directory}"
        )

    paths_by_match_id: dict[int, Path] = {}
    for parquet_path in parquet_files:
        try:
            match_id = int(parquet_path.stem)
        except ValueError as error:
            raise ValueError(
                f"Processed {dataset_name} filenames must be numeric "
                f"match IDs: {parquet_path.name}"
            ) from error
        if match_id in paths_by_match_id:
            raise ValueError(
                f"Duplicate processed {dataset_name} match ID {match_id}: "
                f"{paths_by_match_id[match_id]} and {parquet_path}"
            )
        paths_by_match_id[match_id] = parquet_path

    for match_id, parquet_path in paths_by_match_id.items():
        expected_name = f"{match_id}.parquet"
        if parquet_path.name != expected_name:
            raise ValueError(
                f"Noncanonical processed {dataset_name} filename: "
                f"{parquet_path}; expected {expected_name}"
            )
    return set(paths_by_match_id)


def discover_match_ids(
    events_dir: str | Path = PROCESSED_EVENTS_DIRECTORY,
    tracking_dir: str | Path = PROCESSED_TRACKING_DIRECTORY,
) -> tuple[int, ...]:
    """Discover matching sets of canonical processed match files."""
    event_match_ids = _discover_processed_match_ids(
        events_dir,
        "event",
    )
    tracking_match_ids = _discover_processed_match_ids(
        tracking_dir,
        "tracking",
    )

    if event_match_ids != tracking_match_ids:
        events_only = sorted(event_match_ids - tracking_match_ids)
        tracking_only = sorted(tracking_match_ids - event_match_ids)
        raise ValueError(
            "Processed event and tracking match IDs do not match; "
            f"events only: {events_only}; tracking only: {tracking_only}"
        )

    return tuple(sorted(event_match_ids))


def run_pipeline(match_id: int, *, overwrite: bool = OVERWRITE) -> Path:
    """Build one integrated match dataset and log its output path.

    Args:
        match_id: Match identifier used for processed inputs and output.
        overwrite: Replace an existing integrated output when True.
            When False, reuse an existing file without reading inputs.
            Missing outputs are created regardless of this option.

    Returns:
        The integrated match Parquet path.
    """
    output_path = possession_load(match_id, overwrite=overwrite)
    logger.info("Integration pipeline output: %s", output_path)
    return output_path


def main() -> None:
    """Build integrated possession files for configured matches."""
    configure_logging()
    logger.info(PIPELINE_DIVIDER)
    logger.info("INTEGRATION PIPELINE")
    logger.info(PIPELINE_DIVIDER)
    started_at = perf_counter()
    try:
        for match_id in discover_match_ids():
            logger.info("Integrating processed match: %d", match_id)
            run_pipeline(match_id)
    finally:
        logger.info(
            "Integration pipeline runtime: %s",
            format_pipeline_runtime(perf_counter() - started_at),
        )
        logger.info(PIPELINE_DIVIDER + "\n")


if __name__ == "__main__":
    main()
