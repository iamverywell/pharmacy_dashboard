"""Rule-based and Claude AI-powered business insights."""
import os
import datetime
from typing import Optional
import pandas as pd

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

SYSTEM_PROMPT = (
    "You are an expert pharmacy sales analyst with 15 years of experience in retail pharmacy "
    "operations, inventory management, and demand forecasting. Provide concise, actionable "
    "business insights based on sales data. Focus on: restocking recommendations, demand trends, "
    "revenue optimization, and risk areas. Use markdown bullet points for clarity. Be specific "
    "with numbers and percentages from the data provided."
)

SEASONAL_TIPS = {
    12: ("Cold & Flu", "Winter flu season — increase Cold & Flu inventory by ~150%."),
    1:  ("Cold & Flu", "Peak flu season — monitor Cold & Flu stock daily."),
    2:  ("Cold & Flu", "Late flu season — maintain elevated Cold & Flu inventory."),
    3:  ("Allergy",    "Spring allergy season begins — stock antihistamines now."),
    4:  ("Allergy",    "Peak allergy season — ensure Allergy products are well-stocked."),
    5:  ("Allergy",    "Allergy season continuing — review Loratadine / Cetirizine levels."),
    8:  ("Vitamins",   "Back-to-school period — Multivitamin demand typically rises."),
    11: ("Vitamins",   "Holiday season approaching — Vitamin/supplement gift buying peaks."),
}


def get_rule_based_insights(
    kpis: dict,
    category_df: pd.DataFrame,
    product_df: pd.DataFrame,
    restock_df: pd.DataFrame,
) -> list[dict]:
    insights = []
    month = datetime.datetime.now().month

    if not category_df.empty:
        top = category_df.iloc[0]
        insights.append({
            "type": "success",
            "title": f"Top Category: {top['category']}",
            "message": f"Generated ${top['revenue']:,.0f} in revenue with {top['quantity']:,} units sold.",
        })

    if not restock_df.empty:
        high = restock_df[restock_df["avg_daily_demand"] > 5].head(3)
        for _, row in high.iterrows():
            insights.append({
                "type": "warning",
                "title": f"High Demand — {row['name']}",
                "message": (
                    f"Avg daily demand: {row['avg_daily_demand']} units | "
                    f"Reorder point: {row['reorder_point']} | "
                    f"Supplier: {row['supplier']}"
                ),
            })

    if month in SEASONAL_TIPS:
        cat, msg = SEASONAL_TIPS[month]
        insights.append({"type": "info", "title": f"Seasonal Alert — {cat}", "message": msg})

    if kpis.get("total_revenue", 0) > 0:
        avg = kpis["total_revenue"] / max(kpis.get("days_active", 1), 1)
        insights.append({
            "type": "info",
            "title": "Revenue Performance",
            "message": f"Avg daily revenue: ${avg:,.0f} across {kpis.get('products_sold', 0)} products.",
        })

    return insights


def build_summary_text(
    kpis: dict, category_df: pd.DataFrame, product_df: pd.DataFrame
) -> str:
    lines = [
        "=== PHARMACY SALES SUMMARY ===",
        f"Total Revenue     : ${kpis.get('total_revenue', 0):,.2f}",
        f"Total Units Sold  : {kpis.get('total_units', 0):,}",
        f"Active Products   : {kpis.get('products_sold', 0)}",
        f"Days in Period    : {kpis.get('days_active', 0)}",
        "",
        "--- CATEGORY PERFORMANCE ---",
    ]
    for _, row in category_df.iterrows():
        lines.append(f"  {row['category']:<18} ${row['revenue']:>10,.0f}  ({row['quantity']:,} units)")

    if not product_df.empty:
        lines += ["", "--- TOP 5 PRODUCTS ---"]
        for _, row in product_df.head(5).iterrows():
            lines.append(
                f"  {row['name']:<25} ${row['total_revenue']:>10,.0f}  "
                f"({row['revenue_share_pct']:.1f}% of total)"
            )
    return "\n".join(lines)


def get_ai_insights(summary_text: str, api_key: Optional[str] = None) -> str:
    if not HAS_ANTHROPIC:
        return "_Anthropic package not installed. Run: `pip install anthropic`_"

    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return "_No API key provided. Enter your Anthropic API key in the sidebar._"

    client = anthropic.Anthropic(api_key=key)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": (
                    "Analyze this pharmacy sales data and provide:\n"
                    "1. Key performance observations\n"
                    "2. Top 3 restocking recommendations\n"
                    "3. Revenue growth opportunities\n"
                    "4. Risk areas to watch\n\n"
                    f"{summary_text}"
                ),
            }
        ],
    )
    return response.content[0].text
