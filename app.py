"""
app.py — Sales Forecasting & Demand Intelligence Dashboard
------------------------------------------------------------
Run locally with:   streamlit run app.py
Deployed on Streamlit Community Cloud (see DEPLOYMENT.md).

This app reads pre-computed artifacts from the /artifacts folder (produced by
analysis.ipynb) instead of retraining models on every page load. This is the
standard pattern for a dashboard: heavy model training happens offline in the
notebook, the dashboard just visualizes the results.
"""

import os
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")

ARTIFACT_DIR = "artifacts"


@st.cache_data
def load_raw_data():
    df = pd.read_csv("train.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    return df


@st.cache_data
def load_artifacts():
    data = {}
    data["monthly_sales"] = pd.read_csv(
        os.path.join(ARTIFACT_DIR, "monthly_sales.csv"), index_col=0, parse_dates=True
    ).iloc[:, 0]
    data["comparison"] = pd.read_csv(os.path.join(ARTIFACT_DIR, "model_comparison.csv"))
    data["segment_forecasts"] = pd.read_csv(
        os.path.join(ARTIFACT_DIR, "segment_forecasts.csv"), index_col=0, parse_dates=True
    )
    data["anomalies"] = pd.read_csv(
        os.path.join(ARTIFACT_DIR, "anomalies.csv"), index_col=0, parse_dates=True
    )
    data["clusters"] = pd.read_csv(os.path.join(ARTIFACT_DIR, "subcategory_clusters.csv"))
    with open(os.path.join(ARTIFACT_DIR, "best_model.txt")) as f:
        data["best_model"] = f.read().strip()
    return data


df = load_raw_data()
artifacts = load_artifacts()

st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)

# ---------------------------------------------------------------------------
# PAGE 1 — SALES OVERVIEW
# ---------------------------------------------------------------------------
if page == "Sales Overview":
    st.title("Sales Overview Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        region_filter = st.multiselect(
            "Filter by Region", options=sorted(df["Region"].unique()),
            default=sorted(df["Region"].unique())
        )
    with col2:
        category_filter = st.multiselect(
            "Filter by Category", options=sorted(df["Category"].unique()),
            default=sorted(df["Category"].unique())
        )

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]

    total_sales = filtered["Sales"].sum()   
    total_orders = filtered["Order ID"].nunique()
    avg_order_value = total_sales / total_orders if total_orders else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Sales", f"${total_sales:,.0f}")
    m2.metric("Total Orders", f"{total_orders:,}")
    m3.metric("Avg Order Value", f"${avg_order_value:,.2f}")

    st.subheader("Total Sales by Year")
    yearly = filtered.groupby("Year")["Sales"].sum().reset_index()
    st.plotly_chart(px.bar(yearly, x="Year", y="Sales", text_auto=".2s"), use_container_width=True)

    st.subheader("Monthly Sales Trend")
    monthly = filtered.set_index("Order Date")["Sales"].resample("MS").sum().reset_index()
    st.plotly_chart(px.line(monthly, x="Order Date", y="Sales", markers=True), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Sales by Region")
        region_sales = filtered.groupby("Region")["Sales"].sum().reset_index()
        st.plotly_chart(px.pie(region_sales, names="Region", values="Sales", hole=0.4),
                         use_container_width=True)
    with c2:
        st.subheader("Sales by Category")
        cat_sales = filtered.groupby("Category")["Sales"].sum().reset_index()
        st.plotly_chart(px.pie(cat_sales, names="Category", values="Sales", hole=0.4),
                         use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 2 — FORECAST EXPLORER
# ---------------------------------------------------------------------------
elif page == "Forecast Explorer":
    st.title("Forecast Explorer")

    seg_cols = list(artifacts["segment_forecasts"].columns)
    selection = st.selectbox("Select Category or Region", options=seg_cols)
    horizon = st.slider("Forecast horizon (months ahead)", min_value=1, max_value=3, value=3)

    hist_col_map = {
        "Furniture (Category)": ("Category", "Furniture"),
        "Technology (Category)": ("Category", "Technology"),
        "Office Supplies (Category)": ("Category", "Office Supplies"),
        "West (Region)": ("Region", "West"),
        "East (Region)": ("Region", "East"),
    }
    col_name, col_value = hist_col_map[selection]
    hist = (
        df[df[col_name] == col_value]
        .set_index("Order Date")["Sales"]
        .resample("MS").sum()
        .tail(12)
    )

    forecast = artifacts["segment_forecasts"][selection].dropna().iloc[:horizon]

    combined = pd.concat([hist, forecast])
    combined_df = combined.reset_index()
    combined_df.columns = ["Date", "Sales"]
    combined_df["Type"] = ["Actual"] * len(hist) + ["Forecast"] * len(forecast)

    st.subheader(f"{selection} — last 12 months + {horizon}-month forecast")
    fig = px.line(combined_df, x="Date", y="Sales", color="Type", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecasted values")
    st.dataframe(forecast.rename("Forecasted Sales ($)").to_frame())

    st.subheader(f"Best Model: {artifacts['best_model']}")
    best_row = artifacts["comparison"][artifacts["comparison"]["Model"] == artifacts["best_model"]].iloc[0]
    mcol1, mcol2 = st.columns(2)
    mcol1.metric("MAE (overall monthly model)", f"${best_row['MAE']:,.0f}")
    mcol2.metric("RMSE (overall monthly model)", f"${best_row['RMSE']:,.0f}")
    st.caption(
        "MAE/RMSE shown are from the overall monthly SARIMA/Prophet/XGBoost "
        "comparison in the notebook (Task 3). Segment-level forecasts above use "
        "the same lag-feature methodology applied per category/region (Task 4)."
    )
    with st.expander("Full model comparison table"):
        st.dataframe(artifacts["comparison"])

# ---------------------------------------------------------------------------
# PAGE 3 — ANOMALY REPORT
# ---------------------------------------------------------------------------
elif page == "Anomaly Report":
    st.title("Anomaly Report")

    weekly = df.set_index("Order Date")["Sales"].resample("W").sum().reset_index()
    anomalies = artifacts["anomalies"].reset_index()
    anomalies.columns = ["Order Date"] + list(anomalies.columns[1:])

    fig = px.line(weekly, x="Order Date", y="Sales", title="Weekly Sales with Detected Anomalies")
    fig.add_scatter(
        x=anomalies["Order Date"], y=anomalies["Sales"], mode="markers",
        marker=dict(color="red", size=10, symbol="x"), name="Anomaly"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detected Anomaly Weeks")
    st.dataframe(
        anomalies[["Order Date", "Sales", "zscore", "flagged_by"]]
        .sort_values("Order Date")
        .reset_index(drop=True)
    )
    st.caption(
        "`flagged_by` shows whether Isolation Forest, the Z-score method, or "
        "both methods flagged that week — see analysis.ipynb Task 5 for the "
        "full methodology and interpretation."
    )

# ---------------------------------------------------------------------------
# PAGE 4 — PRODUCT DEMAND SEGMENTS
# ---------------------------------------------------------------------------
elif page == "Product Demand Segments":
    st.title("Product Demand Segments")

    clusters = artifacts["clusters"]

    st.subheader("Sub-Category Clusters (PCA projection)")
    if "PC1" in clusters.columns and "PC2" in clusters.columns:
        fig = px.scatter(
            clusters, x="PC1", y="PC2", color="ClusterLabel", text="Sub-Category",
            hover_data=["TotalSales", "GrowthRate", "Volatility"]
        )
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("PCA coordinates not found in artifacts — showing table only.")

    st.subheader("Sub-Categories by Demand Cluster")
    st.dataframe(
        clusters[["Sub-Category", "TotalSales", "GrowthRate", "Volatility", "ClusterLabel"]]
        .sort_values("ClusterLabel")
        .reset_index(drop=True)
    )

    st.subheader("Recommended stocking strategy")
    strategy = {
        "High Volume, Stable Demand": "Steady safety stock; simple reorder-point replenishment.",
        "Growing Demand": "Increase safety stock ahead of trend; review reorder points monthly.",
        "Declining Demand": "Reduce stock levels; avoid large bulk orders; consider clearance pricing.",
        "Low Volume, High Volatility": "Stock conservatively; favor smaller, faster replenishment cycles.",
    }
    for label, advice in strategy.items():
        if label in clusters["ClusterLabel"].values:
            st.markdown(f"**{label}:** {advice}")

st.sidebar.markdown("---")
st.sidebar.caption("Sales Forecasting & Demand Intelligence System — Week 3 & 4 Internship Project")
