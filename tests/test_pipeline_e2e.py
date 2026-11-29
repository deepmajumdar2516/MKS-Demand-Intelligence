"""End-to-end validation and artifact integrity tests."""

import subprocess
import sys

from src.data_loader import PROJECT_ROOT


def test_processed_artifacts_exist() -> None:
    proc = PROJECT_ROOT / "data" / "processed"
    expected = [
        "cleaned_train.csv",
        "cleaned_test.csv",
        "cleaned_macro_indicators.csv",
        "cleaned_sku_master.csv",
        "cleaned_events_calendar.csv",
        "unconstrained_demand.csv",
        "stockout_analysis.csv",
        "data_quality_report.csv",
        "anomaly_register.csv",
        "unresolved_data_issues.csv",
    ]
    for fname in expected:
        assert (proc / fname).is_file(), f"Missing processed artifact: {fname}"


def test_main_validate_stage_cli() -> None:
    sub_path = PROJECT_ROOT / "outputs" / "forecasts" / "final_submission.csv"
    if not sub_path.is_file():
        return
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--stage", "validate"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"main.py --stage validate failed:\n{proc.stderr}\n{proc.stdout}"


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    assert len(at.exception) == 0, f"Dashboard raised exception(s): {at.exception}"
    assert len(at.tabs) >= 7
