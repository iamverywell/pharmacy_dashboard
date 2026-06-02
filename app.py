"""Pharmacy Sales Forecasting Dashboard — Streamlit app."""
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from modules import database as db
from modules import ml_models as ml
from modules import insights as ins
from modules import tableau_export as te

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pharmacy Sales Dashboard",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONTH_NAMES = {
    "01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr",
    "05": "May", "06": "Jun", "07": "Jul", "08": "Aug",
    "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec",
}
MONTH_ORDER = list(MONTH_NAMES.values())

# ── Database initialisation ───────────────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, "data", "pharmacy_sales.db")

@st.cache_resource(show_spinner="Setting up database with synthetic data…")
def init_db():
    if not os.path.exists(DB_PATH):
        import setup_db
        setup_db.create_database(DB_PATH)
    return DB_PATH


db_path = init_db()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💊 Pharmacy Dashboard")
    st.caption("Pharmacy Sales Forecasting System")
    st.markdown("---")

    min_date_str, max_date_str = db.get_date_range(db_path)
    min_date = datetime.strptime(min_date_str, "%Y-%m-%d").date()
    max_date = datetime.strptime(max_date_str, "%Y-%m-%d").date()

    st.subheader("Filters")
    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    start = date_range[0].strftime("%Y-%m-%d") if len(date_range) >= 1 else min_date_str
    end   = date_range[1].strftime("%Y-%m-%d") if len(date_range) >= 2 else max_date_str

    stores_df = db.run_query(db_path, "SELECT store_id, name FROM stores ORDER BY store_id")
    store_map  = {"All Stores": None}
    store_map.update({r["name"]: r["store_id"] for _, r in stores_df.iterrows()})
    sel_store_name = st.selectbox("Store", list(store_map.keys()))
    sel_store_id   = store_map[sel_store_name]

    cats_list = db.run_query(db_path, "SELECT DISTINCT category FROM products ORDER BY category")["category"].tolist()

    st.markdown("---")
    st.subheader("AI Settings")
    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        placeholder="sk-ant-…",
        help="Optional — needed only for AI Insights tab",
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.title("💊 Pharmacy Sales Forecasting Dashboard")
st.caption(f"Period: **{start}** → **{end}**  |  Store: **{sel_store_name}**")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Trends & Seasonality",
    "🤖 ML Forecasting",
    "💡 AI Insights",
    "🗄️ SQL & Tableau Export",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    kpis = db.get_kpis(db_path, start, end, sel_store_id)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue",     f"${kpis['total_revenue']:,.0f}")
    c2.metric("Total Units Sold",  f"{int(kpis['total_units']):,}")
    avg_daily = kpis["total_revenue"] / max(kpis["days_active"], 1)
    c3.metric("Avg Daily Revenue", f"${avg_daily:,.0f}")
    c4.metric("Products Tracked",  f"{int(kpis['products_sold'])}")

    left, right = st.columns([3, 2])

    with left:
        daily_df = db.get_daily_revenue(db_path, start, end, sel_store_id)
        daily_df["sale_date"] = pd.to_datetime(daily_df["sale_date"])
        daily_df["7d_avg"] = daily_df["revenue"].rolling(7).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily_df["sale_date"], y=daily_df["revenue"],
            mode="lines", name="Daily Revenue",
            line=dict(color="rgba(99,110,250,0.35)", width=1),
        ))
        fig.add_trace(go.Scatter(
            x=daily_df["sale_date"], y=daily_df["7d_avg"],
            mode="lines", name="7-Day Avg",
            line=dict(color="rgb(99,110,250)", width=2.5),
        ))
        fig.update_layout(
            title="Daily Revenue Trend",
            xaxis_title="Date", yaxis_title="Revenue ($)",
            height=340, legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        cat_df = db.get_category_performance(db_path, start, end)
        fig2 = px.bar(
            cat_df, x="revenue", y="category", orientation="h",
            title="Revenue by Category",
            color="revenue", color_continuous_scale="Viridis",
            labels={"revenue": "Revenue ($)", "category": ""},
        )
        fig2.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Top Products")
    prod_df = db.get_product_ranking(db_path, start, end, top_n=10)
    display_prod = prod_df.copy()
    display_prod["total_revenue"]     = display_prod["total_revenue"].apply(lambda x: f"${x:,.0f}")
    display_prod["revenue_share_pct"] = display_prod["revenue_share_pct"].apply(lambda x: f"{x:.1f}%")
    st.dataframe(display_prod, use_container_width=True, hide_index=True)

    st.markdown("#### Store Performance")
    store_perf = db.get_store_performance(db_path, start, end)
    fig3 = px.bar(
        store_perf, x="store", y="revenue", color="store",
        text="revenue", title="Revenue by Store",
        labels={"revenue": "Revenue ($)", "store": ""},
    )
    fig3.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig3.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TRENDS & SEASONALITY
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Sales Trends & Seasonal Patterns")

    ctl1, ctl2 = st.columns(2)
    gran      = ctl1.selectbox("Granularity", ["Daily", "Weekly", "Monthly"], key="gran")
    sel_cat   = ctl2.selectbox("Category", ["All Categories"] + cats_list, key="trend_cat")

    if sel_cat == "All Categories":
        trend_raw = db.get_daily_revenue(db_path, start, end, sel_store_id)
    else:
        trend_raw = db.get_daily_by_category(db_path, start, end, sel_cat)

    trend_raw["sale_date"] = pd.to_datetime(trend_raw["sale_date"])
    ts = trend_raw.set_index("sale_date")

    if gran == "Weekly":
        ts = ts.resample("W").sum()
    elif gran == "Monthly":
        ts = ts.resample("ME").sum()
    ts = ts.reset_index()

    fig_trend = px.line(
        ts, x="sale_date", y="revenue",
        title=f"{gran} Revenue — {sel_cat}",
        labels={"sale_date": "Date", "revenue": "Revenue ($)"},
    )
    fig_trend.update_layout(height=350)
    st.plotly_chart(fig_trend, use_container_width=True)

    # ── Seasonal heatmaps ────────────────────────────────────────────────────
    h_col1, h_col2 = st.columns(2)
    for col, year in zip([h_col1, h_col2], [2023, 2024]):
        with col:
            heat = db.get_monthly_category_heatmap(db_path, year)
            heat["month_name"] = heat["month"].map(MONTH_NAMES)
            pivot = (
                heat.pivot(index="category", columns="month_name", values="revenue")
                    .reindex(columns=MONTH_ORDER)
            )
            fig_h = px.imshow(
                pivot, aspect="auto", color_continuous_scale="YlOrRd",
                title=f"Monthly Revenue Heatmap ({year})",
                labels={"x": "Month", "y": "Category", "color": "Revenue ($)"},
            )
            fig_h.update_layout(height=380)
            st.plotly_chart(fig_h, use_container_width=True)

    # ── Year-over-Year ───────────────────────────────────────────────────────
    st.subheader("Year-over-Year Monthly Revenue")
    yoy = db.get_yoy_monthly(db_path)
    yoy["month_name"] = yoy["month_num"].map(MONTH_NAMES)
    yoy["month_order"] = yoy["month_num"].astype(int)
    yoy = yoy.sort_values("month_order")

    fig_yoy = px.line(
        yoy, x="month_name", y="revenue", color="year",
        markers=True, title="2023 vs 2024 Monthly Revenue",
        labels={"month_name": "Month", "revenue": "Revenue ($)", "year": "Year"},
        category_orders={"month_name": MONTH_ORDER},
    )
    fig_yoy.update_layout(height=360)
    st.plotly_chart(fig_yoy, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ML FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Machine Learning Sales Forecast")
    st.caption("Models trained on all available historical data; test set = last 15% of dates.")

    mc1, mc2, mc3 = st.columns(3)
    fc_cat    = mc1.selectbox("Forecast For", ["All"] + cats_list, key="fc_cat")
    fc_model  = mc2.selectbox("Model", [
        "Random Forest (scikit-learn)",
        "Linear Regression (Polynomial)",
        "Exponential Smoothing (Holt-Winters)",
    ])
    fc_days   = mc3.slider("Forecast Horizon (days)", 30, 180, 90, step=30)

    if st.button("Train & Generate Forecast", type="primary"):
        with st.spinner("Training model and generating forecast…"):
            # ── Fetch training data ────────────────────────────────────────
            if fc_cat == "All":
                raw = db.get_daily_revenue(db_path, min_date_str, max_date_str)
            else:
                raw = db.get_daily_by_category(db_path, min_date_str, max_date_str, fc_cat)
            raw["sale_date"] = pd.to_datetime(raw["sale_date"])

            # ── Train ─────────────────────────────────────────────────────
            if "Random Forest" in fc_model:
                feats = ml.add_time_features(raw)
                model, metrics = ml.train_random_forest(feats)
                fc_df = ml.forecast_rf(model, feats, fc_days)

            elif "Linear Regression" in fc_model:
                feats = ml.add_time_features(raw)
                model_poly, metrics = ml.train_linear_regression(feats)
                fc_df = ml.forecast_lr(model_poly, feats, fc_days)

            else:  # Exponential Smoothing
                series = (
                    raw.set_index("sale_date")["revenue"]
                       .sort_index()
                       .asfreq("D")
                       .interpolate()
                )
                fc_df, metrics = ml.train_and_forecast_ets(series, fc_days)

        # ── Layout: metrics + chart ────────────────────────────────────────
        met_col, chart_col = st.columns([1, 3])

        with met_col:
            st.metric("MAE",  f"${metrics['MAE']:,.0f}")
            st.metric("RMSE", f"${metrics['RMSE']:,.0f}")
            st.metric("MAPE", f"{metrics['MAPE']:.1f}%")
            st.info(f"**{fc_model}**\nForecast: **{fc_days}d**")

        with chart_col:
            if fc_cat == "All":
                hist = db.get_daily_revenue(db_path, start, end, sel_store_id)
            else:
                hist = db.get_daily_by_category(db_path, start, end, fc_cat)
            hist["sale_date"] = pd.to_datetime(hist["sale_date"])

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(
                x=hist["sale_date"], y=hist["revenue"],
                mode="lines", name="Historical",
                line=dict(color="#636EFA", width=1.2),
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc_df["date"], y=fc_df["forecast"],
                mode="lines", name="Forecast",
                line=dict(color="#EF553B", width=2.5, dash="dash"),
            ))
            # 95% confidence band
            fig_fc.add_trace(go.Scatter(
                x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
                y=pd.concat([fc_df["upper"], fc_df["lower"][::-1]]),
                fill="toself",
                fillcolor="rgba(239,85,59,0.12)",
                line=dict(color="rgba(0,0,0,0)"),
                name="95% CI",
            ))
            fig_fc.update_layout(
                title=f"{fc_model} — {fc_cat} ({fc_days}-day Forecast)",
                xaxis_title="Date", yaxis_title="Revenue ($)",
                height=420,
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

        st.markdown("#### Forecast Data")
        fc_show = fc_df.copy()
        for col in ["forecast", "lower", "upper"]:
            fc_show[col] = fc_show[col].apply(lambda x: f"${x:,.0f}")
        st.dataframe(fc_show.rename(columns={
            "date": "Date", "forecast": "Forecast", "lower": "Lower CI", "upper": "Upper CI"
        }), use_container_width=True, hide_index=True)
    else:
        st.info("Select parameters above and click **Train & Generate Forecast**.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — AI INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("AI-Powered Business Insights")

    kpis_i  = db.get_kpis(db_path, start, end, sel_store_id)
    cat_i   = db.get_category_performance(db_path, start, end)
    prod_i  = db.get_product_ranking(db_path, start, end, top_n=10)
    restock = db.get_restock_status(db_path)

    st.markdown("#### Automated Alerts")
    for item in ins.get_rule_based_insights(kpis_i, cat_i, prod_i, restock):
        if item["type"] == "success":
            st.success(f"**{item['title']}**: {item['message']}")
        elif item["type"] == "warning":
            st.warning(f"**{item['title']}**: {item['message']}")
        else:
            st.info(f"**{item['title']}**: {item['message']}")

    st.markdown("#### Restocking Status (Last 30 Days)")
    st.dataframe(restock, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Claude AI Analysis")
    if st.button("Generate AI Insights", type="primary"):
        summary = ins.build_summary_text(kpis_i, cat_i, prod_i)
        with st.spinner("Calling Claude API…"):
            result = ins.get_ai_insights(summary, api_key or None)
        st.markdown(result)
    else:
        st.info(
            "Enter your **Anthropic API key** in the sidebar, then click "
            "**Generate AI Insights** for Claude-powered recommendations."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — SQL & TABLEAU EXPORT
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:

    # ── Jump to Tableau ───────────────────────────────────────────────────────
    st.subheader("Jump to Tableau")

    @st.cache_data(show_spinner="Building Tableau package…")
    def build_tableau_zip(s: str, e: str) -> bytes:
        daily_exp = db.get_daily_revenue(db_path, s, e)
        cat_exp   = db.run_query(db_path, """
            SELECT s.sale_date, p.category,
                   ROUND(SUM(s.revenue), 2) AS revenue,
                   SUM(s.quantity)          AS quantity
            FROM sales s
            JOIN products p ON s.product_id = p.product_id
            GROUP BY s.sale_date, p.category
            ORDER BY s.sale_date, p.category
        """)
        prod_exp  = db.get_product_ranking(db_path, s, e, top_n=20)
        return te.generate_tableau_zip(daily_exp, cat_exp, prod_exp)

    jc1, jc2, jc3 = st.columns(3)

    with jc1:
        zip_bytes = build_tableau_zip(min_date_str, max_date_str)
        st.download_button(
            label="⬇️ Download Tableau Package",
            data=zip_bytes,
            file_name="pharmacy_tableau_package.zip",
            mime="application/zip",
            use_container_width=True,
            help=(
                "Downloads a ZIP containing:\n"
                "• pharmacy_dashboard.twb (Tableau Workbook)\n"
                "• 3 CSV data files\n"
                "• README with connection steps\n\n"
                "Extract → double-click the .twb to open in Tableau Desktop."
            ),
        )
        st.caption("Workbook (.twb) + 3 CSVs + README")

    with jc2:
        st.link_button(
            "🌐 Open Tableau Public",
            url="https://public.tableau.com/app/discover",
            use_container_width=True,
        )
        st.caption("Free cloud version — upload any CSV to start")

    with jc3:
        st.link_button(
            "🖥️ Open Tableau Desktop",
            url="tableau://",
            use_container_width=True,
        )
        st.caption("Launches Tableau Desktop (must be installed)")

    # Embed a Tableau Public view
    st.markdown("---")
    with st.expander("Embed a Tableau Public Dashboard", expanded=False):
        embed_url = st.text_input(
            "Paste your Tableau Public share URL",
            placeholder="https://public.tableau.com/views/YourWorkbook/YourDashboard",
        )
        if embed_url.strip():
            # Convert share URL → embed URL
            embed_src = embed_url.strip()
            if "?" not in embed_src:
                embed_src += "?:embed=yes&:showVizHome=no&:toolbar=yes"
            st.components.v1.iframe(embed_src, height=650, scrolling=True)
        else:
            st.info(
                "Publish your dashboard to Tableau Public, then paste the share URL above "
                "to embed it directly in this app."
            )

    st.markdown("---")

    # ── SQL Explorer ──────────────────────────────────────────────────────────
    st.subheader("SQL Analytics Explorer")

    sql_left, sql_right = st.columns([1, 2])
    with sql_left:
        chosen_query = st.selectbox("Select a Query", list(db.SQL_QUERIES.keys()))
        run_btn = st.button("Run Query", type="primary")

    with sql_right:
        st.code(db.SQL_QUERIES[chosen_query], language="sql")

    if run_btn or "sql_result" in st.session_state:
        if run_btn:
            result_df = db.run_query(db_path, db.SQL_QUERIES[chosen_query])
            st.session_state["sql_result"] = result_df
            st.session_state["sql_name"]   = chosen_query

        if "sql_result" in st.session_state:
            st.markdown(f"**Results — {st.session_state['sql_name']}**")
            st.dataframe(st.session_state["sql_result"], use_container_width=True, hide_index=True)
            csv_bytes = st.session_state["sql_result"].to_csv(index=False).encode()
            st.download_button(
                "Download Results as CSV",
                csv_bytes,
                f"{st.session_state['sql_name'].replace(' ', '_')}.csv",
                "text/csv",
            )

    st.markdown("---")

    # ── Individual CSV exports ────────────────────────────────────────────────
    st.subheader("Individual Data Exports")

    e1, e2, e3 = st.columns(3)

    with e1:
        daily_exp = db.get_daily_revenue(db_path, min_date_str, max_date_str)
        st.download_button(
            "📅 Daily Sales",
            daily_exp.to_csv(index=False),
            "pharmacy_daily_sales.csv", "text/csv",
            use_container_width=True,
        )
        st.caption("Date, Revenue, Quantity")

    with e2:
        cat_exp2 = db.run_query(db_path, """
            SELECT s.sale_date, p.category,
                   ROUND(SUM(s.revenue), 2) AS revenue,
                   SUM(s.quantity)          AS quantity
            FROM sales s
            JOIN products p ON s.product_id = p.product_id
            GROUP BY s.sale_date, p.category
            ORDER BY s.sale_date, p.category
        """)
        st.download_button(
            "📂 Category × Date",
            cat_exp2.to_csv(index=False),
            "pharmacy_category_daily.csv", "text/csv",
            use_container_width=True,
        )
        st.caption("Date, Category, Revenue, Qty")

    with e3:
        prod_exp2 = db.get_product_ranking(db_path, min_date_str, max_date_str, top_n=20)
        st.download_button(
            "💊 Product Summary",
            prod_exp2.to_csv(index=False),
            "pharmacy_product_summary.csv", "text/csv",
            use_container_width=True,
        )
        st.caption("Product KPIs & Revenue Share")
