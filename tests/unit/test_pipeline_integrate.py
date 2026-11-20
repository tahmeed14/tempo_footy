"""Test canonical and complete processed inputs for integration."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from pipelines import pipeline_integrate


@pytest.fixture
def input_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Provide isolated event and tracking directories without data.

    Input is a temporary workspace. Expect two empty directories, so
    tests can exercise filenames without real Parquet contents or data
    writes. This prevents dependence on repository datasets.
    """
    events = tmp_path / "events"
    tracking = tmp_path / "tracking"
    events.mkdir()
    tracking.mkdir()
    return events, tracking


@pytest.mark.parametrize("as_string", [False, True])
def test_integration_discovery_ignores_directories_and_sorts_matches(
    input_dirs: tuple[Path, Path],
    as_string: bool,
) -> None:
    """Discover only immediate regular files with canonical match names.

    Input has empty files for matches 10, 2, 1 in each directory,
    unrelated files, nested Parquets, and matching directories with
    numeric, alias, or nonnumeric names. Expect IDs (1, 2, 10) for Path
    and String arguments. This catches directory inclusion, parsing file
    contents, recursion, false alias errors, and lexical ordering.
    """
    for directory in input_dirs:
        for name in ("10.parquet", "2.parquet", "1.parquet", "notes.txt"):
            (directory / name).touch()
        for name in ("3.parquet", "01.parquet", "notes.parquet", "nested"):
            (directory / name).mkdir()
        (directory / "nested/4.parquet").touch()
    events, tracking = input_dirs

    assert pipeline_integrate.discover_match_ids(
        str(events) if as_string else events,
        str(tracking) if as_string else tracking,
    ) == (1, 2, 10)


@pytest.mark.parametrize("dataset", [0, 1])
@pytest.mark.parametrize("alias", ["01", "+1"])
def test_integration_discovery_rejects_duplicate_numeric_ids(
    input_dirs: tuple[Path, Path],
    dataset: int,
    alias: str,
) -> None:
    """Reject aliases rather than silently collapsing their numeric IDs.

    Input has match 1 in both directories plus an alternate spelling in
    the selected dataset. Expect ValueError naming both paths and ID 1.
    This catches discarded duplicate inputs and filename-order-dependent
    validation that reports only the first alias, hiding the conflict.
    """
    for directory in input_dirs:
        (directory / "1.parquet").touch()
    duplicate = input_dirs[dataset] / f"{alias}.parquet"
    duplicate.touch()

    with pytest.raises(ValueError, match="Duplicate processed") as caught:
        pipeline_integrate.discover_match_ids(*input_dirs)

    assert "match ID 1" in str(caught.value)
    assert str(duplicate) in str(caught.value)
    assert str(input_dirs[dataset] / "1.parquet") in str(caught.value)


@pytest.mark.parametrize("dataset", [0, 1])
@pytest.mark.parametrize("alias", ["01", "+1", " 1"])
def test_integration_discovery_rejects_noncanonical_only_input(
    input_dirs: tuple[Path, Path],
    dataset: int,
    alias: str,
) -> None:
    """Reject aliases even when their canonical counterpart is absent.

    Input has an alias-only match in one directory and canonical match
    1 in the other. Expect ValueError naming the bad path and required
    1.parquet filename. This catches discovery succeeding for a path the
    integration loader will never open.
    """
    (input_dirs[dataset] / f"{alias}.parquet").touch()
    (input_dirs[1 - dataset] / "1.parquet").touch()

    with pytest.raises(ValueError, match="Noncanonical") as caught:
        pipeline_integrate.discover_match_ids(*input_dirs)

    assert str(input_dirs[dataset] / f"{alias}.parquet") in str(caught.value)
    assert "expected 1.parquet" in str(caught.value)


@pytest.mark.parametrize("dataset", [0, 1])
@pytest.mark.parametrize("kind", ["missing", "file", "empty", "dirs_only"])
def test_integration_discovery_requires_regular_inputs(
    input_dirs: tuple[Path, Path],
    dataset: int,
    kind: str,
) -> None:
    """Reject missing input directories and folders without real files.

    Input has valid match 1 in one dataset; the other is absent, a file,
    empty, or contains only matching directories. Expect a missing-input
    error identifying that path. This catches invalid datasets appearing
    complete merely because a folder matches the Parquet suffix.
    """
    directories = list(input_dirs)
    bad = directories[dataset]
    (directories[1 - dataset] / "1.parquet").touch()
    if kind in ("missing", "file"):
        bad.rmdir()
        if kind == "file":
            bad.touch()
    elif kind == "dirs_only":
        (bad / "1.parquet").mkdir()
        (bad / "notes.parquet").mkdir()

    with pytest.raises(FileNotFoundError) as caught:
        pipeline_integrate.discover_match_ids(*directories)

    assert str(bad) in str(caught.value)


@pytest.mark.parametrize("dataset", [0, 1])
def test_integration_discovery_rejects_nonnumeric_files(
    input_dirs: tuple[Path, Path],
    dataset: int,
) -> None:
    """Reject real nonnumeric Parquets instead of ignoring bad inputs.

    Input is match 1 in both folders plus notes.parquet in one. Expect
    ValueError naming notes.parquet, catching confusion between ignored
    matching directories and invalid regular files.
    """
    for directory in input_dirs:
        (directory / "1.parquet").touch()
    (input_dirs[dataset] / "notes.parquet").touch()

    with pytest.raises(ValueError, match="notes.parquet"):
        pipeline_integrate.discover_match_ids(*input_dirs)


def test_integration_discovery_retains_complete_match_set_validation(
    input_dirs: tuple[Path, Path],
) -> None:
    """Reject unmatched datasets rather than keeping their intersection.

    Input has event matches 1, 2 and tracking matches 1, 3. Expect an
    error reporting events-only 2 and tracking-only 3. This catches
    discovery changes silently omitting incomplete matches.
    """
    events, tracking = input_dirs
    for match in (1, 2):
        (events / f"{match}.parquet").touch()
    for match in (1, 3):
        (tracking / f"{match}.parquet").touch()

    with pytest.raises(ValueError) as caught:
        pipeline_integrate.discover_match_ids(*input_dirs)

    assert "events only: [2]" in str(caught.value)
    assert "tracking only: [3]" in str(caught.value)


def test_integration_main_rejects_invalid_discovery_before_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate default input directories before integrating matches.

    Input has valid match 1 and alias-only match 2 in the default event
    folder, with canonical tracking files. Expect a filename error and
    zero run_pipeline calls. This catches writing earlier matches before
    discovering a later invalid input. Logging is mocked; no data joins
    or output writes occur.
    """
    monkeypatch.chdir(tmp_path)
    events = Path("data/processed/gradient_sports/events")
    tracking = Path("data/processed/gradient_sports/tracking")
    events.mkdir(parents=True)
    tracking.mkdir(parents=True)
    for name in ("1.parquet", "02.parquet"):
        (events / name).touch()
    for name in ("1.parquet", "2.parquet"):
        (tracking / name).touch()
    run = Mock()
    monkeypatch.setattr(pipeline_integrate, "run_pipeline", run)
    monkeypatch.setattr(pipeline_integrate, "configure_logging", Mock())

    with pytest.raises(ValueError, match="Noncanonical"):
        pipeline_integrate.main()
    run.assert_not_called()
