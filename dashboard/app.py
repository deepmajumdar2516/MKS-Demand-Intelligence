"""MKS Demand Intelligence — Demand Forecasting & Planning Control Tower (Streamlit App)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forecasting import generate_forecasts

PROC_DIR = ROOT / "data" / "processed"
FC_DIR = ROOT / "outputs" / "forecasts"
REP_DIR = ROOT / "outputs" / "reports"

# ---------------------------------------------------------------------------
# Page Config & Dark Navy Enterprise Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MKS Demand Intelligence | Control Tower",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(180deg, #060B16 0%, #0A1224 100%);
        color: #E2E8F0;
    }
    [data-testid="stSidebar"] {
        background-color: #080F1E;
        border-right: 1px solid #1E293B;
    }
    .kpi-card {
        background: linear-gradient(145deg, #0F1A30 0%, #132240 100%);
        border: 1px solid #1E3A5F;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #38BDF8;
        margin-top: 4px;
    }
    .hero-banner {
        background: linear-gradient(90deg, #0B1933 0%, #102A54 55%, #0C2142 100%);
        border: 1px solid #1D4ED8;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 16px;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #F8FAFC;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #93C5FD;
        margin-top: 4px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #0B1426;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94A3B8;
        font-weight: 600;
        padding: 8px 14px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(15, 26, 48, 0.55)",
    plot_bgcolor="rgba(10, 18, 36, 0.70)",
    font=dict(color="#E2E8F0", size=12),
    margin=dict(l=40, r=25, t=45, b=40),
    hovermode="x unified",
)


def kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_pipeline_artifacts() -> dict[str, pd.DataFrame]:
    """Load processed history, forecasts, quality, anomaly, stockout, and accuracy outputs."""
    data: dict[str, pd.DataFrame] = {}
    files = {
        "history": PROC_DIR / "unconstrained_demand.csv",
        "dq": PROC_DIR / "data_quality_report.csv",
        "unresolved": PROC_DIR / "unresolved_data_issues.csv",
        "anomalies": PROC_DIR / "anomaly_register.csv",
        "stockouts": PROC_DIR / "stockout_analysis.csv",
        "sku_master": PROC_DIR / "cleaned_sku_master.csv",
        "macro": PROC_DIR / "cleaned_macro_indicators.csv",
        "forecast": FC_DIR / "forecast_intervals.csv",
        "submission": FC_DIR / "final_submission.csv",
        "model_comp": REP_DIR / "model_comparison_report.csv",
        "bt_family": REP_DIR / "backtest_by_family.csv",
        "bt_region": REP_DIR / "backtest_by_region.csv",
        "bt_horizon": REP_DIR / "backtest_by_horizon.csv",
        "bt_sbc": REP_DIR / "backtest_by_intermittency.csv",
        "bt_fold": REP_DIR / "backtest_by_fold.csv",
        "cycles": REP_DIR / "customer_ordering_cycles.csv",
        "macro_ll": REP_DIR / "macro_lead_lag_correlations.csv",
        "macro_stab": REP_DIR / "macro_lead_lag_stability.csv",
    }
    for key, path in files.items():
        if path.is_file():
            data[key] = pd.read_csv(path, low_memory=False)
        else:
            data[key] = pd.DataFrame()
    return data


def _apply_filters(
    df: pd.DataFrame,
    families: list[str],
    skus: list[str],
    regions: list[str],
    channels: list[str],
    customers: list[str],
) -> pd.DataFrame:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    if families and "Product_Family" in df.columns:
        mask &= df["Product_Family"].isin(families)
    if skus and "SKU_ID" in df.columns:
        mask &= df["SKU_ID"].isin(skus)
    if regions and "Region" in df.columns:
        mask &= df["Region"].isin(regions)
    if channels and "Sales_Channel" in df.columns:
        mask &= df["Sales_Channel"].isin(channels)
    if customers and "Customer_Name" in df.columns:
        mask &= df["Customer_Name"].isin(customers)
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# Load Data & Header
# ---------------------------------------------------------------------------
artifacts = load_pipeline_artifacts()
hist_df = artifacts["history"]
fc_df = artifacts["forecast"]

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">MKS DEMAND INTELLIGENCE</div>
        <div class="hero-sub">Demand Forecasting &amp; Planning Control Tower &bull; Celeris Automobili Industrial (Jan 2019 &ndash; May 2028)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if hist_df.empty or fc_df.empty:
    st.error("Pipeline outputs not found. Please run `python main.py` first to generate processed data and forecasts.")
    st.stop()

# ---------------------------------------------------------------------------
# Shared Sidebar Filters (Affect Both History and Forecast Views)
# ---------------------------------------------------------------------------
st.sidebar.header("Control Tower Filters")
all_families = sorted(set(hist_df["Product_Family"].dropna()) | set(fc_df["Product_Family"].dropna()))
sel_families = st.sidebar.multiselect("Product Family", all_families, default=[])

sku_pool_df = hist_df if not sel_families else hist_df[hist_df["Product_Family"].isin(sel_families)]
all_skus = sorted(set(sku_pool_df["SKU_ID"].dropna()) | set(fc_df[fc_df["Product_Family"].isin(sel_families)]["SKU_ID"] if sel_families else fc_df["SKU_ID"]))
sel_skus = st.sidebar.multiselect("SKU_ID", all_skus, default=[])

all_regions = sorted(set(hist_df["Region"].dropna()) | set(fc_df["Region"].dropna()))
sel_regions = st.sidebar.multiselect("Region", all_regions, default=[])

all_channels = sorted(set(hist_df["Sales_Channel"].dropna()) | set(fc_df["Sales_Channel"].dropna()))
sel_channels = st.sidebar.multiselect("Sales Channel", all_channels, default=[])

all_customers = sorted(set(hist_df["Customer_Name"].dropna()) | set(fc_df["Customer_Name"].dropna()))
sel_customers = st.sidebar.multiselect("Customer", all_customers, default=[])

st.sidebar.markdown("---")
selected_model_label = fc_df["Selected_Model"].iloc[0] if "Selected_Model" in fc_df.columns else "LightGBM"
st.sidebar.caption(f"Active Production Model: **{selected_model_label}**")
st.sidebar.caption("History: 2019-01 to 2026-10 | Forecast: 2026-11 to 2028-05 (19m)")

h_filt = _apply_filters(hist_df, sel_families, sel_skus, sel_regions, sel_channels, sel_customers)
f_filt = _apply_filters(fc_df, sel_families, sel_skus, sel_regions, sel_channels, sel_customers)

# ---------------------------------------------------------------------------
# Navigation Tabs (5 Mandatory Views + 2 Expert Control Tower Tabs)
# ---------------------------------------------------------------------------
tabs = st.tabs(
    [
        "📊 Executive Overview",
        "🛡️ Data Health",
        "🔍 Demand Explorer",
        "⚠️ Anomaly Monitor",
        "🎯 Forecast & Accuracy",
        "🌐 Macro & What-If Simulator",
        "📦 Planning, Stockouts & Exports",
    ]
)

# ===========================================================================
# VIEW 1: EXECUTIVE OVERVIEW
# ===========================================================================
with tabs[0]:
    st.subheader("Executive Overview: Continuous Historical & 19-Month Forecast Timeline")
    if h_filt.empty and f_filt.empty:
        st.info("No records match the current filter selection. Clear one or more filters to view data.")
    else:
        h_valid = h_filt[h_filt["Unconstrained_Demand"].notna()] if not h_filt.empty else h_filt
        tot_hist_units = float(h_valid["Unconstrained_Demand"].sum()) if not h_valid.empty else 0.0
        tot_shipped_units = float(h_valid["Units_Sold"].sum()) if not h_valid.empty else 0.0
        tot_fc_units = float(f_filt["Units_Sold_Forecast"].sum()) if not f_filt.empty else 0.0
        tot_fc_rev = float(f_filt["Forecast_Revenue_USD"].sum()) if not f_filt.empty else 0.0
        tot_hist_rev = float(h_valid["Unconstrained_Revenue_USD"].sum()) if not h_valid.empty else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kpi_card("Historical Unconstrained", f"{tot_hist_units:,.0f}", f"Shipped: {tot_shipped_units:,.0f} units")
        with c2:
            kpi_card("19-Month Forecast Total", f"{tot_fc_units:,.0f}", f"Avg/Mo: {tot_fc_units / 19:,.0f} units")
        with c3:
            kpi_card("Forecast Revenue (USD)", f"${tot_fc_rev / 1e6:,.2f}M", f"Hist Rev: ${tot_hist_rev / 1e9:,.2f}B")
        with c4:
            uplift = tot_hist_units - tot_shipped_units
            kpi_card("Stockout Demand Uplift", f"+{uplift:,.0f}", "Unconstrained adjustment")
        with c5:
            p90_tot = float(f_filt["P90_Forecast"].sum()) if not f_filt.empty else 0.0
            kpi_card("19M P90 Planning Envelope", f"{p90_tot:,.0f}", f"+{((p90_tot / max(tot_fc_units, 1)) - 1) * 100:.1f}% safety buffer")

        # Continuous timeline (Units + Revenue)
        h_m = (
            h_valid.groupby("Date", as_index=False)
            .agg(Shipped=("Units_Sold", "sum"), Unconstrained=("Unconstrained_Demand", "sum"), Revenue=("Unconstrained_Revenue_USD", "sum"))
            .sort_values("Date")
            if not h_valid.empty
            else pd.DataFrame(columns=["Date", "Shipped", "Unconstrained", "Revenue"])
        )
        f_m = (
            f_filt.groupby("Date", as_index=False)
            .agg(Forecast=("Units_Sold_Forecast", "sum"), P10=("P10_Forecast", "sum"), P90=("P90_Forecast", "sum"), Forecast_Revenue=("Forecast_Revenue_USD", "sum"))
            .sort_values("Date")
            if not f_filt.empty
            else pd.DataFrame(columns=["Date", "Forecast", "P10", "P90", "Forecast_Revenue"])
        )

        col_l, col_r = st.columns(2)
        with col_l:
            fig_u = go.Figure()
            if not h_m.empty:
                fig_u.add_trace(go.Scatter(x=h_m["Date"], y=h_m["Shipped"], name="Historical Shipped", line=dict(color="#64748B", width=1.6, dash="dot")))
                fig_u.add_trace(go.Scatter(x=h_m["Date"], y=h_m["Unconstrained"], name="Historical Unconstrained", line=dict(color="#38BDF8", width=2.4)))
            if not f_m.empty:
                # Connect seamlessly from last historical month
                fc_x = ([h_m["Date"].iloc[-1]] if not h_m.empty else []) + f_m["Date"].tolist()
                fc_y = ([h_m["Unconstrained"].iloc[-1]] if not h_m.empty else []) + f_m["Forecast"].tolist()
                fig_u.add_trace(go.Scatter(x=f_m["Date"], y=f_m["P90"], mode="lines", line=dict(width=0), showlegend=False))
                fig_u.add_trace(go.Scatter(x=f_m["Date"], y=f_m["P10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(59, 130, 246, 0.22)", name="P10–P90 Band"))
                fig_u.add_trace(go.Scatter(x=fc_x, y=fc_y, name="19-Month Forecast", line=dict(color="#F59E0B", width=2.6, dash="dash")))
                fig_u.add_vline(x="2026-10", line_width=1.5, line_dash="dash", line_color="#94A3B8")
            fig_u.update_layout(**PLOTLY_LAYOUT, title="Demand Units: History → 19-Month Forecast", yaxis_title="Units")
            st.plotly_chart(fig_u, width="stretch")

        with col_r:
            fig_rev = go.Figure()
            if not h_m.empty:
                fig_rev.add_trace(go.Scatter(x=h_m["Date"], y=h_m["Revenue"] / 1e6, name="Historical Unconstrained Revenue ($M)", line=dict(color="#10B981", width=2.3)))
            if not f_m.empty:
                rx = ([h_m["Date"].iloc[-1]] if not h_m.empty else []) + f_m["Date"].tolist()
                ry = ([h_m["Revenue"].iloc[-1] / 1e6] if not h_m.empty else []) + (f_m["Forecast_Revenue"] / 1e6).tolist()
                fig_rev.add_trace(go.Scatter(x=rx, y=ry, name="Forecast Revenue ($M)", line=dict(color="#F59E0B", width=2.4, dash="dash")))
                fig_rev.add_vline(x="2026-10", line_width=1.5, line_dash="dash", line_color="#94A3B8")
            fig_rev.update_layout(**PLOTLY_LAYOUT, title="Revenue Trend (USD Millions): History → Forecast", yaxis_title="Revenue ($M)")
            st.plotly_chart(fig_rev, width="stretch")

        # Mix by Product Family, Region, Sales Channel
        m1, m2, m3 = st.columns(3)
        with m1:
            if not f_filt.empty:
                fam_mix = f_filt.groupby("Product_Family", as_index=False)["Units_Sold_Forecast"].sum().sort_values("Units_Sold_Forecast")
                fig_fm = px.bar(fam_mix, x="Units_Sold_Forecast", y="Product_Family", orientation="h", title="19M Forecast by Family", color_discrete_sequence=["#2563EB"])
                fig_fm.update_layout(**PLOTLY_LAYOUT, yaxis_title="", xaxis_title="Units")
                st.plotly_chart(fig_fm, width="stretch")
        with m2:
            if not f_filt.empty:
                reg_mix = f_filt.groupby("Region", as_index=False)["Units_Sold_Forecast"].sum().sort_values("Units_Sold_Forecast")
                fig_rm = px.bar(reg_mix, x="Units_Sold_Forecast", y="Region", orientation="h", title="19M Forecast by Region", color_discrete_sequence=["#0EA5E9"])
                fig_rm.update_layout(**PLOTLY_LAYOUT, yaxis_title="", xaxis_title="Units")
                st.plotly_chart(fig_rm, width="stretch")
        with m3:
            if not f_filt.empty:
                ch_mix = f_filt.groupby("Sales_Channel", as_index=False)["Units_Sold_Forecast"].sum()
                fig_cm = px.pie(ch_mix, names="Sales_Channel", values="Units_Sold_Forecast", hole=0.48, title="19M Forecast by Sales Channel", color_discrete_sequence=["#3B82F6", "#06B6D4", "#10B981", "#F59E0B"])
                fig_cm.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_cm, width="stretch")


# ===========================================================================
# VIEW 2: DATA HEALTH
# ===========================================================================
with tabs[1]:
    st.subheader("Data Health & Automated Cleaning Audit (Before vs After)")
    dq = artifacts["dq"]
    unres = artifacts["unresolved"]
    if dq.empty:
        st.info("Data quality report not available.")
    else:
        dq_map = dq.set_index("metric")
        raw_rows = int(dq_map.loc["train_total_rows", "before"])
        clean_rows = int(dq_map.loc["train_total_rows", "after"])
        dups_removed = int(dq_map.loc["train_duplicate_record_ids", "before"])
        neg_fixed = int(dq_map.loc["train_negative_units_sold", "before"])
        rev_before = int(dq_map.loc["train_revenue_mismatches_gt_0_05", "before"])
        rev_after = int(dq_map.loc["train_revenue_mismatches_gt_0_05", "after"])
        miss_u_before = int(dq_map.loc["train_missing_units_sold", "before"])
        miss_u_after = int(dq_map.loc["train_missing_units_sold", "after"])

        # Documented deterministic Data Quality Score:
        # 100 * (1 - unresolved_issue_cells / total_cleaned_cells)
        total_cells = clean_rows * 15
        unresolved_cells = miss_u_after + int(dq_map.loc["train_unresolved_missing_region", "after"]) + rev_after
        dq_score = 100.0 * (1.0 - unresolved_cells / max(total_cells, 1))

        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            kpi_card("Raw → Cleaned Rows", f"{raw_rows:,} → {clean_rows:,}", f"Removed {dups_removed:,} duplicate IDs")
        with d2:
            kpi_card("Missing Units Fixed", f"{miss_u_before - miss_u_after:,}", f"{miss_u_after} preserved (LatAm ERP)")
        with d3:
            kpi_card("Sign-Flip Quantities", f"{neg_fixed:,} → 0", "Verified vs stockouts")
        with d4:
            kpi_card("Revenue Reconciled", f"{rev_before - rev_after:,}", f"{rev_after} minor variances preserved")
        with d5:
            kpi_card("Post-Clean Quality Score", f"{dq_score:.3f}%", "1 - unresolved_issues / total_cells")

        st.caption(
            "**Data Quality Score Definition:** `100 × (1 - (unresolved_missing_units + unresolved_missing_region + "
            "remaining_minor_invoice_variances) / (cleaned_train_rows × 15 columns))`. All raw records in `data/raw/` remain untouched."
        )

        # Before vs After bar chart
        issue_metrics = dq[~dq["metric"].isin(["train_total_rows", "test_total_rows"])].copy()
        fig_dq = go.Figure()
        fig_dq.add_trace(go.Bar(name="Before Cleaning", x=issue_metrics["metric"], y=issue_metrics["before"], marker_color="#EF4444"))
        fig_dq.add_trace(go.Bar(name="After Cleaning", x=issue_metrics["metric"], y=issue_metrics["after"], marker_color="#10B981"))
        fig_dq.update_layout(**PLOTLY_LAYOUT, barmode="group", title="Data Quality Issues: Before vs After Pipeline Cleaning", xaxis_tickangle=-28, yaxis_title="Affected Records / Cells")
        st.plotly_chart(fig_dq, width="stretch")

        col_dq1, col_dq2 = st.columns(2)
        with col_dq1:
            st.markdown("**Data Quality Audit Table**")
            st.dataframe(dq, width="stretch", hide_index=True)
        with col_dq2:
            st.markdown(f"**Unresolved Issues Exception Log ({len(unres):,} rows)**")
            st.dataframe(unres.head(200), width="stretch", hide_index=True)


# ===========================================================================
# VIEW 3: DEMAND EXPLORER
# ===========================================================================
with tabs[2]:
    st.subheader("Demand Explorer: Hierarchical Drill-Down (Family → SKU → Region → Customer)")
    if h_filt.empty:
        st.info("No historical records match the selected sidebar filters.")
    else:
        c_df = artifacts["cycles"]
        h_valid = h_filt[h_filt["Unconstrained_Demand"].notna()]

        # Drill-down local selectors synchronized with sidebar
        dd1, dd2, dd3, dd4 = st.columns(4)
        with dd1:
            fam_opts = ["All"] + sorted(h_valid["Product_Family"].dropna().unique().tolist())
            d_fam = st.selectbox("Drill Family", fam_opts, key="de_fam")
        sub1 = h_valid if d_fam == "All" else h_valid[h_valid["Product_Family"] == d_fam]
        with dd2:
            sku_opts = ["All"] + sorted(sub1["SKU_ID"].dropna().unique().tolist())
            d_sku = st.selectbox("Drill SKU", sku_opts, key="de_sku")
        sub2 = sub1 if d_sku == "All" else sub1[sub1["SKU_ID"] == d_sku]
        with dd3:
            reg_opts = ["All"] + sorted(sub2["Region"].dropna().unique().tolist())
            d_reg = st.selectbox("Drill Region", reg_opts, key="de_reg")
        sub3 = sub2 if d_reg == "All" else sub2[sub2["Region"] == d_reg]
        with dd4:
            cust_opts = ["All"] + sorted(sub3["Customer_Name"].dropna().unique().tolist())
            d_cust = st.selectbox("Drill Customer", cust_opts, key="de_cust")
        drill = sub3 if d_cust == "All" else sub3[sub3["Customer_Name"] == d_cust]

        if drill.empty:
            st.info("No rows match the selected drill-down hierarchy.")
        else:
            zero_months = int((drill["Unconstrained_Demand"] == 0).sum())
            zero_pct = float((drill["Unconstrained_Demand"] == 0).mean() * 100)
            cyc_sub = c_df.copy()
            if d_fam != "All":
                cyc_sub = cyc_sub[cyc_sub["Product_Family"] == d_fam]
            if d_sku != "All":
                cyc_sub = cyc_sub[cyc_sub["SKU_ID"] == d_sku]
            if d_reg != "All":
                cyc_sub = cyc_sub[cyc_sub["Region"] == d_reg]
            avg_adi = float(cyc_sub["ADI"].mean()) if not cyc_sub.empty else 1.0
            dom_sbc = str(cyc_sub["Intermittency_Class"].mode().iloc[0]) if not cyc_sub.empty else "Smooth"

            e1, e2, e3, e4 = st.columns(4)
            with e1:
                kpi_card("Observed Months", f"{len(drill):,}", f"{drill['Date'].min()} → {drill['Date'].max()}")
            with e2:
                kpi_card("Zero-Demand Months", f"{zero_months:,}", f"{zero_pct:.1f}% of observations")
            with e3:
                kpi_card("Avg Order Interval (ADI)", f"{avg_adi:.2f} mo", f"Dominant SBC: {dom_sbc}")
            with e4:
                lc_info = drill["Lifecycle_Status"].mode().iloc[0] if "Lifecycle_Status" in drill.columns else "Active"
                launch_info = drill["Launch_Date"].iloc[0] if "Launch_Date" in drill.columns else "-"
                kpi_card("Lifecycle Status", str(lc_info), f"Launch: {launch_info}")

            dm_ts = drill.groupby("Date", as_index=False)[["Units_Sold", "Unconstrained_Demand"]].sum().sort_values("Date")
            fig_de = go.Figure()
            fig_de.add_trace(go.Scatter(x=dm_ts["Date"], y=dm_ts["Units_Sold"], name="Shipped Units", line=dict(color="#64748B", dash="dot")))
            fig_de.add_trace(go.Scatter(x=dm_ts["Date"], y=dm_ts["Unconstrained_Demand"], name="Unconstrained Demand", line=dict(color="#38BDF8", width=2.4)))
            fig_de.update_layout(**PLOTLY_LAYOUT, title="Historical Monthly Demand Pattern", yaxis_title="Units")
            st.plotly_chart(fig_de, width="stretch")

            de_c1, de_c2 = st.columns(2)
            with de_c1:
                seas = drill.groupby("Month", as_index=False)["Unconstrained_Demand"].mean()
                fig_seas = px.bar(seas, x="Month", y="Unconstrained_Demand", title="Monthly Seasonality Profile", color_discrete_sequence=["#2563EB"])
                fig_seas.update_layout(**PLOTLY_LAYOUT, xaxis=dict(tickmode="linear", dtick=1))
                st.plotly_chart(fig_seas, width="stretch")
            with de_c2:
                fig_dist = px.histogram(drill, x="Unconstrained_Demand", nbins=35, title="Monthly Demand Volume Distribution", color_discrete_sequence=["#0EA5E9"])
                fig_dist.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_dist, width="stretch")


# ===========================================================================
# VIEW 4: ANOMALY MONITOR
# ===========================================================================
with tabs[3]:
    st.subheader("Anomaly Monitor: Errors Fixed vs Real Business Events Preserved")
    anom = artifacts["anomalies"]
    if anom.empty:
        st.info("Anomaly register is empty.")
    else:
        a_f1, a_f2 = st.columns(2)
        with a_f1:
            cats = sorted(anom["issue_category"].dropna().unique().tolist())
            sel_cats = st.multiselect("Filter Anomaly Category", cats, default=[])
        with a_f2:
            search_sku = st.text_input("Filter by SKU_ID (optional, e.g. BSS-018 or ELA-014)", "")

        anom_v = anom.copy()
        if sel_cats:
            anom_v = anom_v[anom_v["issue_category"].isin(sel_cats)]
        if sel_skus:
            anom_v = anom_v[anom_v["sku_id"].isin(sel_skus) | (anom_v["sku_id"] == "MULTIPLE")]
        if sel_regions:
            anom_v = anom_v[anom_v["region"].isin(sel_regions) | (anom_v["region"] == "Global")]
        if search_sku.strip():
            anom_v = anom_v[anom_v["sku_id"].astype(str).str.contains(search_sku.strip().upper(), na=False)]

        a1, a2, a3 = st.columns(3)
        with a1:
            kpi_card("Registered Anomalies", f"{len(anom_v):,}", f"Categories: {anom_v['issue_category'].nunique()}")
        with a2:
            real_cnt = int(anom_v["issue_category"].str.contains("Real Event|Genuine|Account Change|Ordering-Cycle|Structural", na=False).sum())
            kpi_card("Real Events / Structural Breaks", f"{real_cnt:,}", "Preserved & modeled")
        with a3:
            err_cnt = len(anom_v) - real_cnt
            kpi_card("Data Quality Corrections", f"{err_cnt:,}", "Audited & repaired")

        cat_counts = anom_v["issue_category"].value_counts().reset_index()
        cat_counts.columns = ["issue_category", "count"]
        fig_ac = px.bar(cat_counts.head(15).sort_values("count"), x="count", y="issue_category", orientation="h", title="Top Anomaly Categories", color_discrete_sequence=["#F59E0B"])
        fig_ac.update_layout(**PLOTLY_LAYOUT, yaxis_title="")
        st.plotly_chart(fig_ac, width="stretch")

        # Time-series overlay for a selected SKU from anomaly register
        sku_anoms = anom_v[~anom_v["sku_id"].isin(["ALL", "MULTIPLE", ""])]["sku_id"].dropna().unique().tolist()
        if sku_anoms and not hist_df.empty:
            pick_sku = st.selectbox("Inspect Flagged SKU Time Series", sorted(sku_anoms)[:80])
            s_hist = hist_df[hist_df["SKU_ID"] == pick_sku].groupby("Date", as_index=False)[["Units_Sold", "Unconstrained_Demand"]].sum().sort_values("Date")
            s_flags = anom_v[(anom_v["sku_id"] == pick_sku) & (anom_v["date"].astype(str).str.len() == 7)]
            fig_at = go.Figure()
            fig_at.add_trace(go.Scatter(x=s_hist["Date"], y=s_hist["Unconstrained_Demand"], name=f"{pick_sku} Unconstrained", line=dict(color="#38BDF8", width=2.2)))
            if not s_flags.empty:
                m_pts = s_hist[s_hist["Date"].isin(s_flags["date"])]
                fig_at.add_trace(go.Scatter(x=m_pts["Date"], y=m_pts["Unconstrained_Demand"], mode="markers", marker=dict(color="#EF4444", size=11, symbol="diamond"), name="Flagged Anomaly Month"))
            fig_at.update_layout(**PLOTLY_LAYOUT, title=f"Anomaly Overlay Time Series: {pick_sku}")
            st.plotly_chart(fig_at, width="stretch")

        st.dataframe(anom_v.head(400), width="stretch", hide_index=True)


# ===========================================================================
# VIEW 5: FORECAST & ACCURACY
# ===========================================================================
with tabs[4]:
    st.subheader("Forecast & Backtest Accuracy (19-Month Rolling-Origin Validation)")
    mc = artifacts["model_comp"]
    bt_fam = artifacts["bt_family"]
    bt_reg = artifacts["bt_region"]
    bt_hor = artifacts["bt_horizon"]
    bt_sbc = artifacts["bt_sbc"]

    if mc.empty:
        st.info("Model comparison outputs not available.")
    else:
        best_row = mc.iloc[0]
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            kpi_card("Selected Production Model", str(best_row["model"]), "Lowest out-of-sample WAPE")
        with f2:
            kpi_card("19M Backtest WAPE", f"{best_row['WAPE_pct']:.2f}%", f"MAE: {best_row['MAE']:.2f} | RMSE: {best_row['RMSE']:.2f}")
        with f3:
            kpi_card("19M Forecast Bias", f"{best_row['Bias_pct']:+.2f}%", "Near-zero systematic bias")
        with f4:
            snaive = mc[mc["model"] == "Seasonal_Naive"]
            gain = float(snaive["WAPE_pct"].iloc[0] - best_row["WAPE_pct"]) if not snaive.empty else 0.0
            kpi_card("WAPE Gain vs Seasonal Naive", f"-{gain:.2f} pp", "Out-of-sample improvement")

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            fig_mc = px.bar(mc.sort_values("WAPE_pct"), x="WAPE_pct", y="model", orientation="h", color="Bias_pct", color_continuous_scale="RdBu", title="Model Leaderboard: 19-Month Backtest WAPE (%) & Bias (%)")
            fig_mc.update_layout(**PLOTLY_LAYOUT, yaxis_title="")
            st.plotly_chart(fig_mc, width="stretch")
        with c_m2:
            if not bt_hor.empty:
                top_models = mc["model"].head(5).tolist()
                sub_h = bt_hor[bt_hor["model"].isin(top_models)]
                fig_hr = px.line(sub_h, x="horizon", y="WAPE_pct", color="model", markers=True, title="Horizon Accuracy Curve (Months 1–19 Ahead)")
                fig_hr.update_layout(**PLOTLY_LAYOUT, xaxis=dict(tickmode="linear", dtick=2), yaxis_title="WAPE (%)")
                st.plotly_chart(fig_hr, width="stretch")

        c_seg1, c_seg2 = st.columns(2)
        with c_seg1:
            if not bt_fam.empty:
                sub_f = bt_fam[bt_fam["model"] == str(best_row["model"])].sort_values("WAPE_pct")
                fig_bf = px.bar(sub_f, x="WAPE_pct", y="Product_Family", orientation="h", title=f"{best_row['model']} WAPE (%) by Product Family", color_discrete_sequence=["#0EA5E9"])
                fig_bf.update_layout(**PLOTLY_LAYOUT, yaxis_title="")
                st.plotly_chart(fig_bf, width="stretch")
        with c_seg2:
            if not bt_reg.empty:
                sub_r = bt_reg[bt_reg["model"] == str(best_row["model"])].sort_values("WAPE_pct")
                fig_br = px.bar(sub_r, x="WAPE_pct", y="Region", orientation="h", title=f"{best_row['model']} WAPE (%) by Region", color_discrete_sequence=["#10B981"])
                fig_br.update_layout(**PLOTLY_LAYOUT, yaxis_title="")
                st.plotly_chart(fig_br, width="stretch")

        st.markdown("**Complete Out-of-Sample Model Comparison Table**")
        st.dataframe(mc, width="stretch", hide_index=True)

        if not bt_sbc.empty:
            st.markdown("**Performance by Demand Intermittency Regime (Syntetos-Boylan)**")
            st.dataframe(bt_sbc[bt_sbc["model"].isin(mc["model"].head(4))], width="stretch", hide_index=True)


# ===========================================================================
# VIEW 6 (OPTIONAL EXPERT): MACRO LEAD/LAG HEATMAP & WHAT-IF SCENARIO SIMULATOR
# ===========================================================================
with tabs[5]:
    st.subheader("Macroeconomic Lead/Lag Analysis & Live What-If Scenario Simulator")
    m_stab = artifacts["macro_stab"]
    if not m_stab.empty:
        piv = m_stab.pivot(index="Product_Family", columns="Macro_Indicator", values="Full_Corr")
        fig_hm = px.imshow(
            piv,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-0.85,
            zmax=0.85,
            aspect="auto",
            title="Peak Cross-Correlation by Family & Macro Indicator (with Best Lag & Regime Stability Table Below)",
        )
        fig_hm.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_hm, width="stretch")
        with st.expander("View Macro Lead/Lag Stability (2020–2022 vs 2023–2026)"):
            st.dataframe(m_stab.sort_values("Full_Corr", key=abs, ascending=False), width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### Live Model-Backed Macro What-If Scenario Simulator")
    st.caption("Adjust macroeconomic assumptions across the 19-month forecast window (2026-11 to 2028-05) and run the trained model ensemble.")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        pmi_d = st.slider("ISM PMI Shift (pts)", -8.0, 8.0, -3.0, 0.5)
    with w2:
        auto_d = st.slider("Auto Production YoY Shift (%)", -10.0, 10.0, 0.0, 0.5)
    with w3:
        raw_d = st.slider("Raw Material Cost Index Shift", -20.0, 20.0, 0.0, 1.0)
    with w4:
        ev_d = st.slider("EV Adoption Index Shift", -10.0, 15.0, 0.0, 0.5)

    if st.button("Run What-If Scenario Simulation", type="primary"):
        with st.spinner("Running recursive 19-month scenario simulation..."):
            scen_res = generate_forecasts(
                pmi_delta=pmi_d,
                auto_prod_delta=auto_d,
                raw_mat_delta=raw_d,
                ev_index_delta=ev_d,
                save_outputs=False,
            )
            scen_fc = _apply_filters(
                scen_res["intervals"], sel_families, sel_skus, sel_regions, sel_channels, sel_customers
            )
            base_m = f_filt.groupby("Date", as_index=False)["Units_Sold_Forecast"].sum().rename(columns={"Units_Sold_Forecast": "Baseline"})
            scen_m = scen_fc.groupby("Date", as_index=False)["Units_Sold_Forecast"].sum().rename(columns={"Units_Sold_Forecast": "Scenario"})
            comp = base_m.merge(scen_m, on="Date", how="inner")
            comp["Delta_Units"] = comp["Scenario"] - comp["Baseline"]
            tot_b = int(comp["Baseline"].sum())
            tot_s = int(comp["Scenario"].sum())
            delta_pct = ((tot_s / max(tot_b, 1)) - 1.0) * 100.0

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                kpi_card("Baseline 19M Forecast", f"{tot_b:,}", "Current macro trajectory")
            with sc2:
                kpi_card("Scenario 19M Forecast", f"{tot_s:,}", f"PMI {pmi_d:+.1f}, AutoYoY {auto_d:+.1f}, EV {ev_d:+.1f}")
            with sc3:
                kpi_card("Scenario Impact", f"{tot_s - tot_b:+,} units", f"{delta_pct:+.2f}% vs baseline")

            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(x=comp["Date"], y=comp["Baseline"], name="Baseline Forecast", line=dict(color="#38BDF8", width=2.3)))
            fig_sc.add_trace(go.Scatter(x=comp["Date"], y=comp["Scenario"], name="What-If Scenario", line=dict(color="#F59E0B", width=2.5, dash="dash")))
            fig_sc.update_layout(**PLOTLY_LAYOUT, title="Baseline vs What-If Scenario Monthly Trajectory", yaxis_title="Units")
            st.plotly_chart(fig_sc, width="stretch")


# ===========================================================================
# VIEW 7 (OPTIONAL EXPERT): PROCUREMENT P90, LIFECYCLE, STOCKOUTS, EXCEPTIONS & EXPORTS
# ===========================================================================
with tabs[6]:
    st.subheader("Procurement Planning (P90), Lifecycle, Stockouts, Exceptions & Downloads")
    so_df = _apply_filters(artifacts["stockouts"], sel_families, sel_skus, sel_regions, [], [])
    sm_df = artifacts["sku_master"]

    p_tab1, p_tab2, p_tab3, p_tab4, p_tab5 = st.tabs(
        [
            "Procurement Plan (P90)",
            "SKU Lifecycle & Replacements",
            "Stockouts & Lost Sales",
            "Planner Exception List",
            "CSV Data Downloads",
        ]
    )

    with p_tab1:
        if f_filt.empty:
            st.info("No forecast rows match filters.")
        else:
            proc_plan = (
                f_filt.groupby(["SKU_ID", "SKU_Description", "Product_Family", "Region"], as_index=False)
                .agg(
                    Baseline_P50_19M=("Units_Sold_Forecast", "sum"),
                    Procurement_P90_19M=("P90_Forecast", "sum"),
                    Expected_Revenue_USD=("Forecast_Revenue_USD", "sum"),
                    P90_Budget_USD=("P90_Revenue_USD", "sum"),
                )
            )
            proc_plan["Safety_Stock_Buffer_Units"] = proc_plan["Procurement_P90_19M"] - proc_plan["Baseline_P50_19M"]
            proc_plan = proc_plan.sort_values("Procurement_P90_19M", ascending=False)
            st.markdown("**Top SKU-Region Procurement Commitments (P90 Target vs P50 Expected Demand)**")
            st.dataframe(proc_plan.head(150), width="stretch", hide_index=True)

    with p_tab2:
        lc_counts = sm_df["Lifecycle_Status"].value_counts().reset_index()
        lc_counts.columns = ["Lifecycle_Status", "SKU_Count"]
        st.dataframe(lc_counts, width="stretch", hide_index=True)
        rep_skus = sm_df[sm_df["Replaces_SKU"].notna() | sm_df["EOL_Date"].notna()][
            ["SKU_ID", "Product_Family", "Powertrain_Application", "Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]
        ]
        st.markdown("**Phase-Out (EOL) & Successor (`Replaces_SKU`) Transition Schedule**")
        st.dataframe(rep_skus, width="stretch", hide_index=True)

    with p_tab3:
        if so_df.empty:
            st.info("No stockout events match current filters.")
        else:
            s_req = float(so_df["Requested_Units"].sum())
            s_shp = float(so_df["Shipped_Units"].sum())
            s_lost = float(so_df["Lost_Units"].sum())
            s_lrev = float(so_df["Estimated_Lost_Revenue_USD"].sum())
            sk1, sk2, sk3 = st.columns(3)
            with sk1:
                kpi_card("Recorded Stockout Events", f"{len(so_df):,}", f"Avg Fill Rate: {so_df['Fill_Rate_Pct'].mean():.1f}%")
            with sk2:
                kpi_card("Lost Units (Unfulfilled)", f"{s_lost:,.0f}", f"Requested: {s_req:,.0f} vs Shipped: {s_shp:,.0f}")
            with sk3:
                kpi_card("Estimated Lost Revenue", f"${s_lrev / 1e6:,.2f}M", "Historical shortage impact")

            so_r = so_df.groupby("Reason", as_index=False)[["Requested_Units", "Shipped_Units", "Lost_Units"]].sum().sort_values("Lost_Units")
            fig_so = px.bar(so_r, x="Lost_Units", y="Reason", orientation="h", title="Lost Units by Stockout Root Cause", color_discrete_sequence=["#EF4444"])
            fig_so.update_layout(**PLOTLY_LAYOUT, yaxis_title="")
            st.plotly_chart(fig_so, width="stretch")

    with p_tab4:
        if f_filt.empty:
            st.info("No forecast rows match filters.")
        else:
            ex = f_filt.groupby(["SKU_ID", "Product_Family", "Region", "Lifecycle_Status", "Intermittency_Class"], as_index=False).agg(
                P50_19M=("Units_Sold_Forecast", "sum"),
                P90_19M=("P90_Forecast", "sum"),
                Zero_Months_FC=("Units_Sold_Forecast", lambda s: int((s == 0).sum())),
                Has_EOL=("EOL_Date", lambda s: bool(s.notna().any())),
                Is_Replacement=("Replaces_SKU", lambda s: bool(s.notna().any())),
            )
            ex["Uncertainty_Ratio"] = (ex["P90_19M"] - ex["P50_19M"]) / np.maximum(ex["P50_19M"], 1.0)
            exceptions = ex[
                ex["Has_EOL"]
                | ex["Is_Replacement"]
                | (ex["Intermittency_Class"].isin(["Lumpy", "Intermittent"]))
                | (ex["Uncertainty_Ratio"] > 0.65)
            ].sort_values("Uncertainty_Ratio", ascending=False)
            st.markdown(f"**Planner Exception Queue ({len(exceptions):,} SKU-Region series requiring attention)**")
            st.dataframe(exceptions.head(200), width="stretch", hide_index=True)

    with p_tab5:
        st.markdown("**Download Verified Pipeline & Hackathon Deliverables**")
        sub_df = artifacts["submission"]
        if not sub_df.empty:
            st.download_button(
                "Download final_submission.csv (58,219 rows)",
                data=sub_df.to_csv(index=False).encode("utf-8"),
                file_name="final_submission.csv",
                mime="text/csv",
            )
        if not f_filt.empty:
            st.download_button(
                "Download Filtered Forecast Intervals (P10/P50/P90)",
                data=f_filt.to_csv(index=False).encode("utf-8"),
                file_name="filtered_forecast_intervals.csv",
                mime="text/csv",
            )
        if not artifacts["anomalies"].empty:
            st.download_button(
                "Download Anomaly Register CSV",
                data=artifacts["anomalies"].to_csv(index=False).encode("utf-8"),
                file_name="anomaly_register.csv",
                mime="text/csv",
            )
        if not artifacts["dq"].empty:
            st.download_button(
                "Download Data Quality Report CSV",
                data=artifacts["dq"].to_csv(index=False).encode("utf-8"),
                file_name="data_quality_report.csv",
                mime="text/csv",
            )
