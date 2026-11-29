"""Model evaluation metrics, segmented backtest reporting, and accuracy charts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), and Forecast Bias (%)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    if len(yt) == 0:
        return {
            "n_rows": 0,
            "actual_sum": 0.0,
            "pred_sum": 0.0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "WAPE_pct": np.nan,
            "Bias_pct": np.nan,
        }

    err = yp - yt
    abs_err = np.abs(err)
    sum_abs_actual = float(np.sum(np.abs(yt)))
    sum_actual = float(np.sum(yt))
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    wape = float(np.sum(abs_err) / sum_abs_actual * 100.0) if sum_abs_actual > 0 else 0.0
    bias = float(np.sum(err) / sum_actual * 100.0) if sum_actual > 0 else 0.0

    return {
        "n_rows": int(len(yt)),
        "actual_sum": round(sum_actual, 2),
        "pred_sum": round(float(np.sum(yp)), 2),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "WAPE_pct": round(wape, 4),
        "Bias_pct": round(bias, 4),
    }


def _aggregate_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute forecast metrics across arbitrary segment dimensions."""
    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        m = compute_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
        row = dict(zip(group_cols, keys))
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_backtest_predictions(
    backtest_df: pd.DataFrame,
    reports_dir: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate overall, family, region, horizon, and intermittency accuracy reports."""
    rep = Path(reports_dir) if reports_dir else PROJECT_ROOT / "outputs" / "reports"
    fig = Path(figures_dir) if figures_dir else PROJECT_ROOT / "outputs" / "figures"
    rep.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    df = backtest_df.copy()
    df["horizon_bucket"] = pd.cut(
        df["horizon"],
        bins=[0, 3, 6, 12, 19],
        labels=["1-3m", "4-6m", "7-12m", "13-19m"],
    ).astype(str)

    overall = _aggregate_metrics(df, ["model"]).sort_values("WAPE_pct").reset_index(drop=True)
    by_fold = _aggregate_metrics(df, ["fold", "model"]).sort_values(["fold", "WAPE_pct"])
    by_family = _aggregate_metrics(df, ["model", "Product_Family"]).sort_values(["Product_Family", "WAPE_pct"])
    by_region = _aggregate_metrics(df, ["model", "Region"]).sort_values(["Region", "WAPE_pct"])
    by_horizon = _aggregate_metrics(df, ["model", "horizon"]).sort_values(["model", "horizon"])
    by_horizon_bucket = _aggregate_metrics(df, ["model", "horizon_bucket"]).sort_values(["horizon_bucket", "WAPE_pct"])
    by_sbc = _aggregate_metrics(df, ["model", "Intermittency_Class"]).sort_values(["Intermittency_Class", "WAPE_pct"])

    overall.to_csv(rep / "model_comparison_report.csv", index=False)
    by_fold.to_csv(rep / "backtest_by_fold.csv", index=False)
    by_family.to_csv(rep / "backtest_by_family.csv", index=False)
    by_region.to_csv(rep / "backtest_by_region.csv", index=False)
    by_horizon.to_csv(rep / "backtest_by_horizon.csv", index=False)
    by_horizon_bucket.to_csv(rep / "backtest_by_horizon_bucket.csv", index=False)
    by_sbc.to_csv(rep / "backtest_by_intermittency.csv", index=False)

    # Save concise backtest predictions sample/summary
    _save_evaluation_charts(overall, by_horizon, fig)
    LOGGER.info("Model evaluation complete. Top model: %s (WAPE=%.2f%%)", overall.iloc[0]["model"], overall.iloc[0]["WAPE_pct"])
    return {
        "overall": overall,
        "by_fold": by_fold,
        "by_family": by_family,
        "by_region": by_region,
        "by_horizon": by_horizon,
        "by_horizon_bucket": by_horizon_bucket,
        "by_sbc": by_sbc,
    }


def _save_evaluation_charts(
    overall: pd.DataFrame,
    by_horizon: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Save clean model comparison & horizon decay evaluation figures."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)

    ov_sorted = overall.sort_values("WAPE_pct", ascending=True)
    colors = ["#0284C7" if i == 0 else "#3B82F6" if i < 3 else "#64748B" for i in range(len(ov_sorted))]
    ax1.barh(ov_sorted["model"], ov_sorted["WAPE_pct"], color=colors)
    for idx, (_, r) in enumerate(ov_sorted.iterrows()):
        ax1.text(r["WAPE_pct"] + 0.3, idx, f"{r['WAPE_pct']:.2f}% (Bias {r['Bias_pct']:+.1f}%)", va="center", fontsize=8)
    ax1.set_xlim(0, ov_sorted["WAPE_pct"].max() * 1.28)
    ax1.set_title("19-Month Rolling Backtest: Overall WAPE (%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("WAPE (%) - Lower is Better")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for model_name in ov_sorted["model"].head(5):
        sub = by_horizon[by_horizon["model"] == model_name].sort_values("horizon")
        ax2.plot(sub["horizon"], sub["WAPE_pct"], marker="o", markersize=3.5, linewidth=1.8, label=model_name)
    ax2.set_title("Forecast Error (WAPE %) Across 1-19 Month Horizon", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Forecast Horizon (Months Ahead)")
    ax2.set_ylabel("WAPE (%)")
    ax2.set_xticks(range(1, 20, 2))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "07_model_comparison_and_horizon_wape.png")
    plt.close(fig)
