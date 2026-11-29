"""Unit tests verifying leak-free feature generation and test-set mapping."""

import numpy as np

from src.feature_engineering import (
    HIST_END_IDX,
    build_demand_panel,
    extract_step_features,
)


def test_panel_build_and_test_alignment() -> None:
    panel = build_demand_panel()
    assert len(panel.test_index_map) == 58219
    assert (panel.test_index_map["series_idx"] >= 0).all()
    assert (panel.test_index_map["t_idx"] > HIST_END_IDX).all()


def test_zero_target_leakage() -> None:
    panel = build_demand_panel()
    t_test = 60  # 2024-01
    active_idx = np.where(panel.active_mask[:, t_test])[0][:50]

    feat_orig = extract_step_features(panel, panel.demand_mat, t_test, active_idx)

    # Perturb current month t_test AND all future months (> t_test)
    mutated = panel.demand_mat.copy()
    mutated[active_idx, t_test:] = 999999.0
    feat_mutated = extract_step_features(panel, mutated, t_test, active_idx)

    assert feat_orig.equals(feat_mutated), "Leakage detected: features at t depend on >= t targets!"
