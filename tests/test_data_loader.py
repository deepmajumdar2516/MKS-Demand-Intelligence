"""Unit and integration tests for Stage 1 raw data loading and profiling."""

from pathlib import Path

import pytest

from src.data_loader import (
    EXPECTED_COLUMNS,
    RAW_FILES,
    load_raw_datasets,
    verify_raw_files,
)


def test_all_raw_files_present() -> None:
    paths = verify_raw_files()
    assert set(paths.keys()) == set(RAW_FILES.keys())
    for p in paths.values():
        assert p.is_file()
        assert p.stat().st_size > 0


def test_verify_raw_files_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_raw_files(tmp_path / "does_not_exist")


def test_load_raw_datasets_schemas() -> None:
    datasets = load_raw_datasets()
    assert set(datasets.keys()) == set(RAW_FILES.keys())
    for name, expected_cols in EXPECTED_COLUMNS.items():
        assert list(datasets[name].columns) == expected_cols
        assert len(datasets[name]) > 0
