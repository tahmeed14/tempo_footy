"""Test discovery of distinct regular tracking inputs."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from pipelines import pipeline_tracking
from tempoctrl.gradient_sports.ingest import discover_tracking_files


@pytest.mark.parametrize("as_string", [False, True])
def test_tracking_discovery_filters_and_orders_inputs(
    tmp_path: Path,
    as_string: bool,
) -> None:
    """Return only immediate regular files in numeric match order.

    Input contains matches 10, 2, and 1, unrelated extensions, a nested
    file, and numeric, alias, and nonnumeric matching directory names.
    Expected tuples contain only 1, 2, and 10 with original paths. File
    contents are invalid compressed data and must never be parsed.
    This catches lexical sorting, directory inclusion, recursion, and
    false alias or filename errors caused by directories.
    """
    for name in (
        "10.jsonl.bz2", "2.jsonl.bz2", "1.jsonl.bz2",
        "notes.txt", "3.jsonl", "4.bz2",
    ):
        (tmp_path / name).write_text("not compressed", encoding="utf-8")
    for name in (
        "101.jsonl.bz2", "01.jsonl.bz2", "notes.jsonl.bz2", "nested"
    ):
        (tmp_path / name).mkdir()
    (tmp_path / "nested/5.jsonl.bz2").touch()

    result = discover_tracking_files(str(tmp_path) if as_string else tmp_path)

    assert result == tuple(
        (match_id, tmp_path / f"{match_id}.jsonl.bz2")
        for match_id in (1, 2, 10)
    )


def test_tracking_discovery_preserves_default_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discover the default raw tracking path relative to the workspace.

    Input is one empty match-101 file under the default directory in a
    temporary workspace. Expect the original relative path and ID 101,
    catching path changes introduced by moving discovery into ingest.
    """
    path = Path("data/raw/gradient_sports/tracking/101.jsonl.bz2")
    (tmp_path / path.parent).mkdir(parents=True)
    (tmp_path / path).touch()
    monkeypatch.chdir(tmp_path)

    assert discover_tracking_files() == ((101, path),)


@pytest.mark.parametrize("kind", ["missing", "file", "empty", "dirs_only"])
def test_tracking_discovery_rejects_missing_inputs(
    tmp_path: Path,
    kind: str,
) -> None:
    """Reject invalid directories and folders without regular inputs.

    Input is absent, a regular file, empty, or contains only matching
    directories. Expect FileNotFoundError with the input path. This
    catches false successful discovery or directories treated as files.
    """
    path = tmp_path / "tracking"
    if kind == "file":
        path.touch()
    elif kind != "missing":
        path.mkdir()
        if kind == "dirs_only":
            (path / "101.jsonl.bz2").mkdir()
            (path / "notes.jsonl.bz2").mkdir()

    with pytest.raises(FileNotFoundError) as caught:
        discover_tracking_files(path)

    assert str(path) in str(caught.value)


def test_tracking_discovery_rejects_nonnumeric_files(tmp_path: Path) -> None:
    """Reject real tracking files without numeric match names.

    Input contains a valid numeric file and notes.jsonl.bz2. Expect a
    ValueError naming the latter, catching ignored malformed inputs.
    """
    (tmp_path / "101.jsonl.bz2").touch()
    (tmp_path / "notes.jsonl.bz2").touch()

    with pytest.raises(ValueError, match="notes.jsonl.bz2"):
        discover_tracking_files(tmp_path)


@pytest.mark.parametrize("alias", ["01", "001", "+1"])
def test_tracking_discovery_rejects_numeric_aliases(
    tmp_path: Path,
    alias: str,
) -> None:
    """Reject distinct filenames that resolve to the same numeric ID.

    Input contains 1.jsonl.bz2 and a second spelling of match 1. Expect
    ValueError containing both paths and canonical ID 1. This catches
    processing a match twice or reusing the wrong input under one cache.
    """
    first = tmp_path / "1.jsonl.bz2"
    second = tmp_path / f"{alias}.jsonl.bz2"
    first.touch()
    second.touch()

    message = "Duplicate raw tracking match ID 1"
    with pytest.raises(ValueError, match=message) as caught:
        discover_tracking_files(tmp_path)

    assert str(first) in str(caught.value)
    assert str(second) in str(caught.value)


def test_tracking_main_uses_ingest_discovery_before_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use corrected discovery before any pipeline work begins.

    Input is a temporary default directory with two aliases for match
    1. Mock run_pipeline and logging to avoid data writes. Expect the
    imported ingest function, a duplicate-ID error, and zero pipeline
    calls, catching stale local discovery or partial processing.
    """
    raw = tmp_path / "data/raw/gradient_sports/tracking"
    raw.mkdir(parents=True)
    (raw / "1.jsonl.bz2").touch()
    (raw / "01.jsonl.bz2").touch()
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(pipeline_tracking, "run_pipeline", run)
    monkeypatch.setattr(pipeline_tracking, "configure_logging", Mock())

    assert pipeline_tracking.discover_tracking_files is discover_tracking_files
    with pytest.raises(ValueError, match="Duplicate raw tracking match ID"):
        pipeline_tracking.main()
    run.assert_not_called()
