"""All SQL query functions for the dashboard."""
import sqlite3
import pandas as pd
from typing import Optional


def run_query(db_path: str, sql: str, params: tuple = ()) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_date_range(db_path: str) -> tuple[str, str]:
    df = run_query(db_path, "SELECT MIN(sale_date) as mn, MAX(sale_date) as mx FROM sales")
    return df["mn"][0], df["mx"][0]


def get_kpis(db_path: str, start: str, end: str, store_id: Optional[int] = None) -> dict:
    store_filter = f"AND store_id = {store_id}" if store_id else ""
    df = run_query(db_path, f"""
        SELECT
            ROUND(SUM(revenue), 2)       AS total_revenue,
            SUM(quantity)                AS total_units,
            COUNT(DISTINCT sale_date)    AS days_active,
            COUNT(DISTINCT product_id)   AS products_sold
        FROM sales
        WHERE sale_date BETWEEN ? AND ? {store_filter}
    """, (start, end))
    return df.iloc[0].to_dict()


def get_daily_revenue(db_path: str, start: str, end: str, store_id: Optional[int] = None) -> pd.DataFrame:
    store_filter = f"AND store_id = {store_id}" if store_id else ""
    return run_query(db_path, f"""
        SELECT
            sale_date,
            ROUND(SUM(revenue), 2) AS revenue,
            SUM(quantity)          AS quantity
        FROM sales
        WHERE sale_date BETWEEN ? AND ? {store_filter}
        GROUP BY sale_date
        ORDER BY sale_date
    """, (start, end))


def get_category_performance(db_path: str, start: str, end: str) -> pd.DataFrame:
    return run_query(db_path, """
        SELECT
            p.category,
            ROUND(SUM(s.revenue), 2)                          AS revenue,
            SUM(s.quantity)                                    AS quantity,
            ROUND(SUM(s.revenue) / COUNT(DISTINCT s.sale_date), 2) AS avg_daily_revenue
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        WHERE s.sale_date BETWEEN ? AND ?
        GROUP BY p.category
        ORDER BY revenue DESC
    """, (start, end))


def get_product_ranking(db_path: str, start: str, end: str, top_n: int = 10) -> pd.DataFrame:
    return run_query(db_path, """
        SELECT
            p.name,
            p.category,
            p.unit_price,
            ROUND(SUM(s.revenue), 2)  AS total_revenue,
            SUM(s.quantity)           AS total_quantity,
            ROUND(SUM(s.revenue) * 100.0 / (
                SELECT SUM(revenue) FROM sales WHERE sale_date BETWEEN ? AND ?
            ), 2) AS revenue_share_pct
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        WHERE s.sale_date BETWEEN ? AND ?
        GROUP BY p.product_id
        ORDER BY total_revenue DESC
        LIMIT ?
    """, (start, end, start, end, top_n))


def get_store_performance(db_path: str, start: str, end: str) -> pd.DataFrame:
    return run_query(db_path, """
        SELECT
            st.name     AS store,
            st.location,
            ROUND(SUM(s.revenue), 2)                             AS revenue,
            SUM(s.quantity)                                       AS quantity,
            ROUND(SUM(s.revenue) / COUNT(DISTINCT s.sale_date), 2) AS avg_daily_revenue
        FROM sales s
        JOIN stores st ON s.store_id = st.store_id
        WHERE s.sale_date BETWEEN ? AND ?
        GROUP BY st.store_id
        ORDER BY revenue DESC
    """, (start, end))


def get_monthly_category_heatmap(db_path: str, year: int) -> pd.DataFrame:
    return run_query(db_path, """
        SELECT
            strftime('%m', s.sale_date) AS month,
            p.category,
            ROUND(SUM(s.revenue), 2)    AS revenue
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        WHERE strftime('%Y', s.sale_date) = ?
        GROUP BY month, p.category
        ORDER BY month, p.category
    """, (str(year),))


def get_daily_by_category(db_path: str, start: str, end: str, category: str) -> pd.DataFrame:
    return run_query(db_path, """
        SELECT
            s.sale_date,
            ROUND(SUM(s.revenue), 2) AS revenue,
            SUM(s.quantity)          AS quantity
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        WHERE s.sale_date BETWEEN ? AND ?
          AND p.category = ?
        GROUP BY s.sale_date
        ORDER BY s.sale_date
    """, (start, end, category))


def get_restock_status(db_path: str) -> pd.DataFrame:
    return run_query(db_path, """
        WITH recent AS (
            SELECT product_id, SUM(quantity) AS qty_30d
            FROM sales
            WHERE sale_date >= date('now', '-30 days')
            GROUP BY product_id
        )
        SELECT
            p.name,
            p.category,
            p.reorder_point,
            COALESCE(r.qty_30d, 0)           AS sold_last_30d,
            ROUND(COALESCE(r.qty_30d, 0) / 30.0, 1) AS avg_daily_demand,
            p.supplier
        FROM products p
        LEFT JOIN recent r ON p.product_id = r.product_id
        ORDER BY avg_daily_demand DESC
    """)


def get_yoy_monthly(db_path: str) -> pd.DataFrame:
    return run_query(db_path, """
        SELECT
            strftime('%m', sale_date) AS month_num,
            strftime('%Y', sale_date) AS year,
            ROUND(SUM(revenue), 2)    AS revenue
        FROM sales
        WHERE strftime('%Y', sale_date) IN ('2023', '2024')
        GROUP BY month_num, year
        ORDER BY month_num, year
    """)


# ── Named SQL queries shown in the SQL Explorer tab ──────────────────────────

SQL_QUERIES: dict[str, str] = {
    "Monthly Revenue by Category": """
SELECT
    strftime('%Y-%m', s.sale_date)  AS month,
    p.category,
    ROUND(SUM(s.revenue), 2)        AS revenue,
    SUM(s.quantity)                 AS units_sold
FROM sales s
JOIN products p ON s.product_id = p.product_id
GROUP BY month, p.category
ORDER BY month, revenue DESC;""",

    "Top 10 Products by Revenue": """
SELECT
    p.name,
    p.category,
    ROUND(SUM(s.revenue), 2) AS total_revenue,
    SUM(s.quantity)          AS total_units,
    ROUND(AVG(p.unit_price), 2) AS avg_price
FROM sales s
JOIN products p ON s.product_id = p.product_id
GROUP BY p.product_id
ORDER BY total_revenue DESC
LIMIT 10;""",

    "Store Performance Comparison": """
SELECT
    st.name                                              AS store,
    ROUND(SUM(s.revenue), 2)                             AS total_revenue,
    SUM(s.quantity)                                      AS total_units,
    COUNT(DISTINCT s.sale_date)                          AS active_days,
    ROUND(SUM(s.revenue) / COUNT(DISTINCT s.sale_date), 2) AS avg_daily_revenue
FROM sales s
JOIN stores st ON s.store_id = st.store_id
GROUP BY st.store_id
ORDER BY total_revenue DESC;""",

    "Seasonal Demand Analysis": """
SELECT
    CASE strftime('%m', sale_date)
        WHEN '01' THEN 'January'   WHEN '02' THEN 'February'
        WHEN '03' THEN 'March'     WHEN '04' THEN 'April'
        WHEN '05' THEN 'May'       WHEN '06' THEN 'June'
        WHEN '07' THEN 'July'      WHEN '08' THEN 'August'
        WHEN '09' THEN 'September' WHEN '10' THEN 'October'
        WHEN '11' THEN 'November'  WHEN '12' THEN 'December'
    END                              AS month,
    p.category,
    ROUND(AVG(s.revenue), 2)         AS avg_daily_revenue
FROM sales s
JOIN products p ON s.product_id = p.product_id
GROUP BY strftime('%m', sale_date), p.category
ORDER BY strftime('%m', sale_date), avg_daily_revenue DESC;""",

    "Year-over-Year Revenue Growth": """
SELECT
    p.category,
    ROUND(SUM(CASE WHEN strftime('%Y', s.sale_date) = '2023' THEN s.revenue ELSE 0 END), 2) AS revenue_2023,
    ROUND(SUM(CASE WHEN strftime('%Y', s.sale_date) = '2024' THEN s.revenue ELSE 0 END), 2) AS revenue_2024,
    ROUND(
        (SUM(CASE WHEN strftime('%Y', s.sale_date) = '2024' THEN s.revenue ELSE 0 END) -
         SUM(CASE WHEN strftime('%Y', s.sale_date) = '2023' THEN s.revenue ELSE 0 END)) /
         SUM(CASE WHEN strftime('%Y', s.sale_date) = '2023' THEN s.revenue ELSE 0 END) * 100,
    1) AS yoy_growth_pct
FROM sales s
JOIN products p ON s.product_id = p.product_id
GROUP BY p.category
ORDER BY yoy_growth_pct DESC;""",

    "Restocking Risk Assessment": """
WITH monthly_avg AS (
    SELECT product_id,
           ROUND(SUM(quantity) / 24.0, 0) AS avg_monthly_units
    FROM sales
    GROUP BY product_id
)
SELECT
    p.name,
    p.category,
    p.reorder_point,
    COALESCE(ma.avg_monthly_units, 0) AS avg_monthly_demand,
    p.supplier,
    CASE
        WHEN COALESCE(ma.avg_monthly_units, 0) > p.reorder_point * 1.5 THEN 'HIGH RISK'
        WHEN COALESCE(ma.avg_monthly_units, 0) > p.reorder_point       THEN 'MODERATE RISK'
        ELSE 'OK'
    END AS stock_status
FROM products p
LEFT JOIN monthly_avg ma ON p.product_id = ma.product_id
ORDER BY avg_monthly_demand DESC;""",
}
