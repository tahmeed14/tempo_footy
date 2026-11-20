"""Build processed tracking datasets for configured matches."""

import logging
from pathlib import Path
from time import perf_counter

from tempoctrl.gradient_sports.ingest import (
    discover_tracking_files,
    resolve_tracking_paths,
    scan_tracking,
    stage_tracking,
    tracking_stage_is_current,
)
from tempoctrl.gradient_sports.tracking_load import load_tracking
from tempoctrl.gradient_sports.tracking_transform import transform_tracking
from tempoctrl.pipeline_runtime import format_pipeline_runtime

logger = logging.getLogger(__name__)
PIPELINE_DIVIDER = "=" * 72
OVERWRITE_STAGE = False
OVERWRITE_PROCESSED = True


def configure_logging() -> None:
    """Configure logging at the executable pipeline boundary."""
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def run_pipeline(
    match_id: int,
    tracking_path: str | Path | None = None,
    *,
    overwrite_stage: bool = OVERWRITE_STAGE,
    overwrite_processed: bool = OVERWRITE_PROCESSED,
) -> tuple[Path, Path]:
    """Build processed tracking data with independent overwrite options.

    Args:
        match_id: Match identifier used for staged and processed files.
        tracking_path: Optional custom raw tracking JSONL.BZ2 path.
        overwrite_stage: Force restaging even when the cache is current.
            Missing or stale stages are rebuilt regardless of this flag.
        overwrite_processed: Replace an existing processed output.
            Missing processed outputs are written even when False.

    Returns:
        The staged path followed by the processed output path.

    Restaging with overwrite_processed=False preserves any existing
    processed file. Enable both options to rebuild both retained layers.
    """
    raw_path, expected_staged_path = resolve_tracking_paths(
        match_id,
        tracking_path,
    )
    if tracking_stage_is_current(
        match_id, overwrite=overwrite_stage, raw_path=raw_path
    ):
        logger.info(
            "Loading staged tracking file: %s",
            expected_staged_path,
        )
    else:
        logger.info(
            "Processing raw tracking file (staging may take longer): %s",
            raw_path,
        )

    staged_path = stage_tracking(
        match_id, overwrite=overwrite_stage, raw_path=tracking_path
    )
    df_out = scan_tracking(staged_path)
    df_out = transform_tracking(df_out)
    processed_path = load_tracking(
        df_out,
        match_id,
        overwrite=overwrite_processed,
    )
    output_paths = staged_path, processed_path
    for output_path in output_paths:
        logger.info("Tracking pipeline output: %s", output_path)
    return output_paths


def main() -> None:
    """Build tracking outputs and log the complete pipeline runtime."""
    configure_logging()
    logger.info(PIPELINE_DIVIDER)
    logger.info("TRACKING PIPELINE")
    logger.info(PIPELINE_DIVIDER)
    started_at = perf_counter()
    try:
        for match_id, tracking_path in discover_tracking_files():
            run_pipeline(match_id, tracking_path)
    finally:
        logger.info(
            "Tracking pipeline runtime: %s",
            format_pipeline_runtime(perf_counter() - started_at),
        )
        logger.info(PIPELINE_DIVIDER + "\n")


if __name__ == "__main__":
    main()
