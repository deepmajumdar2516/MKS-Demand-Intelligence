"""Exploratory Data Analysis, macro lead/lag stability, and visualization suite."""

from __future__ import annotations

import json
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

# Cohesive dark navy / slate / electric blue publication styling
PALETTE = ["#00B4D8", "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899"]


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10, color="#0F172A")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color="#334155")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def compute_macro_lead_lag(
    unconstrained_df: pd.DataFrame,
    macro_clean: pd.DataFrame,
    max_lag: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute family-level cross-correlations with macro indicators at lags 0..max_lag and check regime stability."""
    df = unconstrained_df[unconstrained_df["Unconstrained_Demand"].notna()].copy()
    fam_monthly = (
        df.groupby(["Date", "Product_Family"], as_index=False)["Unconstrained_Demand"]
        .sum()
        .pivot(index="Date", columns="Product_Family", values="Unconstrained_Demand")
        .sort_index()
    )
    # Use YoY log-diff / growth to avoid spurious correlation with shared trend
    fam_yoy = fam_monthly.pct_change(12).dropna(how="all")

    macro = macro_clean.set_index("Date").sort_index()
    ind_cols = [c for c in macro.columns if c not in ("Year", "Month")]

    rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    for fam in fam_yoy.columns:
        y = fam_yoy[fam].dropna()
        for ind in ind_cols:
            s = macro[ind]
            best_lag = 0
            best_corr = 0.0
            for lag in range(0, max_lag + 1):
                shifted = s.shift(lag)
                common = y.index.intersection(shifted.dropna().index)
                if len(common) < 24:
                    continue
                corr = float(y.loc[common].corr(shifted.loc[common]))
                if np.isfinite(corr):
                    rows.append(
                        {
                            "Product_Family": fam,
                            "Macro_Indicator": ind,
                            "Lag_Months": lag,
                            "Pearson_Corr": round(corr, 4),
                        }
                    )
                    if abs(corr) > abs(best_corr):
                        best_corr = corr
                        best_lag = lag

            # Stability check: 2020-01..2022-12 vs 2023-01..2026-10
            shifted_best = s.shift(best_lag)
            c1_idx = [d for d in y.index if "2020-01" <= d <= "2022-12" and d in shifted_best.dropna().index]
            c2_idx = [d for d in y.index if "2023-01" <= d <= "2026-10" and d in shifted_best.dropna().index]
            corr_early = float(y.loc[c1_idx].corr(shifted_best.loc[c1_idx])) if len(c1_idx) >= 12 else np.nan
            corr_late = float(y.loc[c2_idx].corr(shifted_best.loc[c2_idx])) if len(c2_idx) >= 12 else np.nan
            stability_rows.append(
                {
                    "Product_Family": fam,
                    "Macro_Indicator": ind,
                    "Best_Lag_Months": best_lag,
                    "Full_Corr": round(best_corr, 4),
                    "Early_2020_2022_Corr": round(corr_early, 4) if np.isfinite(corr_early) else np.nan,
                    "Late_2023_2026_Corr": round(corr_late, 4) if np.isfinite(corr_late) else np.nan,
                    "Sign_Consistent": bool(
                        np.isfinite(corr_early)
                        and np.isfinite(corr_late)
                        and (np.sign(corr_early) == np.sign(corr_late))
                    ),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(stability_rows)


def compute_series_behavior(unconstrained_df: pd.DataFrame) -> pd.DataFrame:
    """Compute intermittency (ADI, CV2, SBC class) and ordering cycle metrics per SKU-Region."""
    df = unconstrained_df[unconstrained_df["Unconstrained_Demand"].notna()].sort_values("Date")
    rows: list[dict[str, Any]] = []
    for (sku, reg), grp in df.groupby(["SKU_ID", "Region"]):
        vals = grp["Unconstrained_Demand"].to_numpy(dtype=float)
        n = len(vals)
        nz = vals[vals > 0]
        zero_ratio = float((vals == 0).mean())
        if len(nz) >= 2:
            nz_idx = np.where(vals > 0)[0]
            intervals = np.diff(nz_idx)
            adi = float(np.mean(intervals))
            cv2 = float((np.std(nz) / max(np.mean(nz), 1e-9)) ** 2)
        elif len(nz) == 1:
            adi = float(n)
            cv2 = 0.0
        else:
            adi = float(n)
            cv2 = 0.0

        if adi < 1.32 and cv2 < 0.49:
            sbc = "Smooth"
        elif adi < 1.32 and cv2 >= 0.49:
            sbc = "Erratic"
        elif adi >= 1.32 and cv2 < 0.49:
            sbc = "Intermittent"
        else:
            sbc = "Lumpy"

        rows.append(
            {
                "SKU_ID": sku,
                "Region": reg,
                "Product_Family": grp["Product_Family"].iloc[0],
                "Powertrain_Application": grp["Powertrain_Application"].iloc[0],
                "Observed_Months": n,
                "Zero_Months": int((vals == 0).sum()),
                "Zero_Ratio": round(zero_ratio, 4),
                "Mean_Demand": round(float(np.mean(vals)), 2),
                "Mean_NonZero_Demand": round(float(np.mean(nz)) if len(nz) else 0.0, 2),
                "ADI": round(adi, 3),
                "CV2": round(cv2, 3),
                "Intermittency_Class": sbc,
                "Customer_Switches": int(grp["Customer_Name"].nunique() - 1),
            }
        )
    return pd.DataFrame(rows)


def run_eda(
    processed_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full quantitative EDA and generate static figures under outputs/figures/."""
    proc = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    rep = Path(reports_dir) if reports_dir else PROJECT_ROOT / "outputs" / "reports"
    fig = Path(figures_dir) if figures_dir else PROJECT_ROOT / "outputs" / "figures"
    rep.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    ud = pd.read_csv(proc / "unconstrained_demand.csv", low_memory=False)
    macro = pd.read_csv(proc / "cleaned_macro_indicators.csv")
    so = pd.read_csv(proc / "stockout_analysis.csv")
    sm = pd.read_csv(proc / "cleaned_sku_master.csv")

    valid = ud[ud["Unconstrained_Demand"].notna()].copy()

    # 1) Monthly demand shipped vs unconstrained
    monthly = (
        valid.groupby("Date", as_index=False)
        .agg(
            Shipped_Units=("Units_Sold", "sum"),
            Unconstrained_Demand=("Unconstrained_Demand", "sum"),
            Revenue_USD=("Revenue_USD", "sum"),
            Unconstrained_Revenue_USD=("Unconstrained_Revenue_USD", "sum"),
            Active_Series=("SKU_ID", "count"),
        )
        .sort_values("Date")
    )
    monthly.to_csv(rep / "eda_monthly_summary.csv", index=False)

    # Figure 1: Shipped vs Unconstrained Timeline
    fig1, ax1 = plt.subplots(figsize=(13, 5.2), dpi=150)
    x = np.arange(len(monthly))
    ax1.plot(x, monthly["Shipped_Units"] / 1e3, color="#64748B", linewidth=1.8, linestyle="--", label="Shipped Units (Cleaned)")
    ax1.plot(x, monthly["Unconstrained_Demand"] / 1e3, color="#0284C7", linewidth=2.4, label="Unconstrained Demand")
    ax1.fill_between(
        x,
        monthly["Shipped_Units"] / 1e3,
        monthly["Unconstrained_Demand"] / 1e3,
        color="#38BDF8",
        alpha=0.25,
        label="Stockout Recovery Gap",
    )
    ticks = np.arange(0, len(monthly), 6)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(monthly["Date"].iloc[ticks], rotation=35, ha="right", fontsize=8)
    _style_ax(ax1, "Celeris Monthly Shipped vs Unconstrained Demand (2019-01 to 2026-10)", "Month", "Units (Thousands)")
    ax1.legend(frameon=False, loc="upper left")
    fig1.tight_layout()
    fig1.savefig(fig / "01_monthly_demand_shipped_vs_unconstrained.png")
    plt.close(fig1)

    # 2) Family, Region, Channel, Powertrain breakdowns
    fam_yr = valid.groupby(["Year", "Product_Family"], as_index=False)["Unconstrained_Demand"].sum()
    reg_yr = valid.groupby(["Year", "Region"], as_index=False)["Unconstrained_Demand"].sum()
    ch_sum = valid.groupby("Sales_Channel", as_index=False)["Unconstrained_Demand"].sum().sort_values("Unconstrained_Demand", ascending=False)
    pt_monthly = valid.groupby(["Date", "Powertrain_Application"], as_index=False)["Unconstrained_Demand"].sum()

    # Figure 2: Family & Region totals
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    fam_tot = valid.groupby("Product_Family")["Unconstrained_Demand"].sum().sort_values()
    ax2a.barh(fam_tot.index, fam_tot.values / 1e6, color="#1D4ED8")
    _style_ax(ax2a, "Total Unconstrained Demand by Product Family", "Million Units")

    reg_tot = valid.groupby("Region")["Unconstrained_Demand"].sum().sort_values()
    ax2b.barh(reg_tot.index, reg_tot.values / 1e6, color="#0EA5E9")
    _style_ax(ax2b, "Total Unconstrained Demand by Region", "Million Units")
    fig2.tight_layout()
    fig2.savefig(fig / "02_demand_by_family_and_region.png")
    plt.close(fig2)

    # 3) Series behavior & intermittency (SBC)
    behavior_df = compute_series_behavior(ud)
    behavior_df.to_csv(rep / "customer_ordering_cycles.csv", index=False)

    # Figure 3: Seasonality & Intermittency
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    season = valid.groupby("Month")["Unconstrained_Demand"].mean()
    season_idx = season / season.mean()
    ax3a.bar(season_idx.index, season_idx.values, color="#2563EB")
    ax3a.axhline(1.0, color="#EF4444", linestyle="--", linewidth=1.2)
    ax3a.set_xticks(range(1, 13))
    _style_ax(ax3a, "Overall Monthly Seasonality Index", "Calendar Month", "Relative Index (1.0 = Avg)")

    sbc_counts = behavior_df["Intermittency_Class"].value_counts()
    ax3b.bar(sbc_counts.index, sbc_counts.values, color=["#10B981", "#F59E0B", "#3B82F6", "#EF4444"][: len(sbc_counts)])
    _style_ax(ax3b, "Syntetos-Boylan Demand Intermittency Classification", "SBC Class", "SKU-Region Series Count")
    fig3.tight_layout()
    fig3.savefig(fig / "03_seasonality_and_intermittency.png")
    plt.close(fig3)

    # 4) Macro lead/lag correlation & stability + EV shift
    lead_lag_df, stability_df = compute_macro_lead_lag(ud, macro, max_lag=6)
    lead_lag_df.to_csv(rep / "macro_lead_lag_correlations.csv", index=False)
    stability_df.to_csv(rep / "macro_lead_lag_stability.csv", index=False)

    # Figure 4: Macro best-lag heatmap + EV powertrain shift
    best_mat = stability_df.pivot(index="Product_Family", columns="Macro_Indicator", values="Full_Corr")
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150, gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = ax4a.imshow(best_mat.values, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    ax4a.set_xticks(np.arange(len(best_mat.columns)))
    ax4a.set_xticklabels([c.replace("_", "\n") for c in best_mat.columns], fontsize=7, rotation=25, ha="right")
    ax4a.set_yticks(np.arange(len(best_mat.index)))
    ax4a.set_yticklabels(best_mat.index, fontsize=8)
    for i in range(best_mat.shape[0]):
        for j in range(best_mat.shape[1]):
            val = best_mat.values[i, j]
            if np.isfinite(val):
                lag_v = int(
                    stability_df[
                        (stability_df["Product_Family"] == best_mat.index[i])
                        & (stability_df["Macro_Indicator"] == best_mat.columns[j])
                    ]["Best_Lag_Months"].iloc[0]
                )
                ax4a.text(j, i, f"{val:+.2f}\n(L{lag_v})", ha="center", va="center", fontsize=6.5, color="#0F172A")
    ax4a.set_title("Macro Lead/Lag Peak Correlation by Family (YoY Growth)", fontsize=11, fontweight="bold")
    fig4.colorbar(im, ax=ax4a, fraction=0.035, pad=0.03)

    pt_piv = pt_monthly.pivot(index="Date", columns="Powertrain_Application", values="Unconstrained_Demand").fillna(0)
    pt_share = pt_piv.div(pt_piv.sum(axis=1), axis=0) * 100.0
    x_pt = np.arange(len(pt_share))
    for i, col in enumerate(["ICE", "EV", "Universal"]):
        if col in pt_share.columns:
            ax4b.plot(x_pt, pt_share[col], label=col, linewidth=2.0, color=PALETTE[i])
    pt_ticks = np.arange(0, len(pt_share), 12)
    ax4b.set_xticks(pt_ticks)
    ax4b.set_xticklabels(pt_share.index[pt_ticks], rotation=30, ha="right", fontsize=8)
    _style_ax(ax4b, "Demand Share Shift: ICE vs EV vs Universal", "Month", "Share of Total Units (%)")
    ax4b.legend(frameon=False)
    fig4.tight_layout()
    fig4.savefig(fig / "04_macro_lead_lag_and_ev_shift.png")
    plt.close(fig4)

    # 5) Stockout reason & lost sales chart
    so_reason = so.groupby("Reason", as_index=False)[["Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]].sum()
    fig5, ax5 = plt.subplots(figsize=(10, 4.8), dpi=150)
    y_pos = np.arange(len(so_reason))
    ax5.barh(y_pos - 0.18, so_reason["Shipped_Units"] / 1e3, height=0.35, color="#0284C7", label="Shipped (k)")
    ax5.barh(y_pos + 0.18, (so_reason["Lost_Units"] + so_reason["Backordered_Units"]) / 1e3, height=0.35, color="#EF4444", label="Unfulfilled: Lost + Backordered (k)")
    ax5.set_yticks(y_pos)
    ax5.set_yticklabels(so_reason["Reason"])
    _style_ax(ax5, "Stockout Impact by Root Cause", "Units (Thousands)")
    ax5.legend(frameon=False)
    fig5.tight_layout()
    fig5.savefig(fig / "05_stockout_lost_sales_analysis.png")
    plt.close(fig5)

    # 6) Lifecycle & Replaces_SKU transition chart
    rep_pairs = sm[sm["Replaces_SKU"].notna() & (sm["Lifecycle_Status"] == "Active")].head(3)
    if not rep_pairs.empty:
        fig6, axes6 = plt.subplots(1, len(rep_pairs), figsize=(14, 4.2), dpi=150)
        if len(rep_pairs) == 1:
            axes6 = [axes6]
        for ax, (_, r) in zip(axes6, rep_pairs.iterrows()):
            old_s, new_s = r["Replaces_SKU"], r["SKU_ID"]
            o_ts = valid[valid["SKU_ID"] == old_s].groupby("Date")["Unconstrained_Demand"].sum()
            n_ts = valid[valid["SKU_ID"] == new_s].groupby("Date")["Unconstrained_Demand"].sum()
            comb = pd.concat([o_ts.rename(old_s), n_ts.rename(new_s)], axis=1).fillna(0).sort_index()
            start_idx = max(0, list(comb.index).index(r["Launch_Date"]) - 6) if r["Launch_Date"] in comb.index else 0
            comb = comb.iloc[start_idx : start_idx + 18]
            ax.plot(np.arange(len(comb)), comb[old_s], label=f"Old: {old_s}", color="#64748B", linestyle="--", linewidth=1.8)
            ax.plot(np.arange(len(comb)), comb[new_s], label=f"New: {new_s}", color="#0284C7", linewidth=2.2)
            t_ticks = np.arange(0, len(comb), 4)
            ax.set_xticks(t_ticks)
            ax.set_xticklabels(comb.index[t_ticks], rotation=35, ha="right", fontsize=7)
            _style_ax(ax, f"Transition: {old_s} -> {new_s}", "", "Units")
            ax.legend(frameon=False, fontsize=8)
        fig6.tight_layout()
        fig6.savefig(fig / "06_replaces_sku_transitions.png")
        plt.close(fig6)

    # Summary JSON
    eda_summary = {
        "total_observed_rows": int(len(valid)),
        "total_shipped_units": float(valid["Units_Sold"].sum()),
        "total_unconstrained_units": float(valid["Unconstrained_Demand"].sum()),
        "stockout_uplift_units": float(valid["Unconstrained_Demand"].sum() - valid["Units_Sold"].sum()),
        "zero_demand_row_pct": round(float((valid["Unconstrained_Demand"] == 0).mean() * 100), 2),
        "intermittency_distribution": behavior_df["Intermittency_Class"].value_counts().to_dict(),
        "customer_switches_detected": int((behavior_df["Customer_Switches"] > 0).sum()),
        "channel_mix": ch_sum.to_dict(orient="records"),
        "macro_sign_consistent_pairs": int(stability_df["Sign_Consistent"].sum()),
        "macro_total_pairs": int(len(stability_df)),
    }
    (rep / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    LOGGER.info("EDA complete: %s", eda_summary)
    return eda_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_eda()
