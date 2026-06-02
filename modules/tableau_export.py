"""Generate a Tableau-ready ZIP package (.twb workbook + CSV data files)."""
import io
import zipfile
from datetime import datetime

import pandas as pd

# ── Column schema definitions ─────────────────────────────────────────────────

COLS_DAILY = [
    {"name": "sale_date", "type": "date"},
    {"name": "revenue",   "type": "real"},
    {"name": "quantity",  "type": "integer"},
]
COLS_CATEGORY = [
    {"name": "sale_date", "type": "date"},
    {"name": "category",  "type": "string"},
    {"name": "revenue",   "type": "real"},
    {"name": "quantity",  "type": "integer"},
]
COLS_PRODUCT = [
    {"name": "name",              "type": "string"},
    {"name": "category",          "type": "string"},
    {"name": "unit_price",        "type": "real"},
    {"name": "total_revenue",     "type": "real"},
    {"name": "total_quantity",    "type": "integer"},
    {"name": "revenue_share_pct", "type": "real"},
]

_TYPE_MAP = {
    "date":    ("129", "date",    "Year",  "dimension", "ordinal"),
    "real":    ("5",   "real",    "Sum",   "measure",   "quantitative"),
    "integer": ("4",   "integer", "Sum",   "measure",   "quantitative"),
    "string":  ("129", "string",  "Count", "dimension", "nominal"),
}


# ── TWB XML generator ─────────────────────────────────────────────────────────

def _build_twb(csv_filename: str, columns: list[dict]) -> str:
    """Return a Tableau Workbook XML string connecting to a local CSV file."""
    table_ref = csv_filename.replace(".csv", "#csv")

    meta_blocks, col_tags, map_tags = [], [], []

    for i, col in enumerate(columns, 1):
        n                            = col["name"]
        rtype, ltype, agg, role, kind = _TYPE_MAP.get(col["type"], _TYPE_MAP["string"])
        caption   = n.replace("_", " ").title()
        agg_attr  = " default-aggregation='Sum'" if role == "measure" else ""

        meta_blocks.append(f"""
         <metadata-record class='column'>
          <remote-name>{n}</remote-name>
          <remote-type>{rtype}</remote-type>
          <local-name>[{n}]</local-name>
          <parent-name>[{table_ref}]</parent-name>
          <remote-alias>{n}</remote-alias>
          <ordinal>{i}</ordinal>
          <family></family>
          <local-type>{ltype}</local-type>
          <aggregation>{agg}</aggregation>
          <contains-null>true</contains-null>
         </metadata-record>""")

        col_tags.append(
            f"  <column caption='{caption}' datatype='{ltype}' name='[{n}]' "
            f"role='{role}' type='{kind}'{agg_attr}/>"
        )
        map_tags.append(f"   <map key='[{n}]' value='[{n}]' />")

    return f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook source-build='2023.3.0' source-platform='mac' version='18.1'
  xmlns:user='http://www.tableausoftware.com/xml/user'>
 <preferences>
  <color-palette name='Tableau 10' type='regular'>
   <color>#4E79A7</color><color>#F28E2B</color><color>#E15759</color>
   <color>#76B7B2</color><color>#59A14F</color><color>#EDC948</color>
   <color>#B07AA1</color><color>#FF9DA7</color><color>#9C755F</color>
   <color>#BAB0AC</color>
  </color-palette>
 </preferences>
 <datasources>
  <datasource caption='Pharmacy Sales' inline='true' name='textscan.pharmacy' version='18.1'>
   <connection class='textscan' dbname='{csv_filename}' default-settings='yes'
    directory='' filename='{csv_filename}' port='' server=''>
    <format-column decimalseparator='.' thousandseparator='' />
    <relation name='{csv_filename}' table='[{table_ref}]' type='table' />
    <cols>
{chr(10).join(map_tags)}
    </cols>
    <metadata-records>{"".join(meta_blocks)}
    </metadata-records>
   </connection>
{chr(10).join(col_tags)}
  </datasource>
 </datasources>
 <worksheets>
 </worksheets>
</workbook>"""


# ── README text ───────────────────────────────────────────────────────────────

def _readme(generated_at: str) -> str:
    return f"""PHARMACY SALES FORECASTING DASHBOARD — TABLEAU PACKAGE
=======================================================
Generated: {generated_at}

CONTENTS
--------
  pharmacy_dashboard.twb        Tableau Workbook (primary entry point)
  pharmacy_daily_sales.csv      Daily total revenue & quantity (731 rows)
  pharmacy_category_daily.csv   Category-level daily breakdown
  pharmacy_product_summary.csv  Product KPIs and revenue-share ranking
  README_tableau.txt            This file

HOW TO OPEN IN TABLEAU DESKTOP
-------------------------------
1. Extract all files into the SAME folder.
2. Double-click  pharmacy_dashboard.twb
3. Tableau will open and prompt "Edit Connection" if it cannot
   auto-locate the CSV.  Click it and navigate to the extracted folder.
4. Select  pharmacy_daily_sales.csv  → OK.

HOW TO OPEN IN TABLEAU PUBLIC (FREE)
--------------------------------------
1. Go to  https://public.tableau.com  → Create → Web Authoring
2. Connect → Upload from Computer → select any CSV from this package.
3. Build your views and publish for free.

RECOMMENDED VISUALIZATIONS
---------------------------
  Revenue Trend     Columns = MONTH(sale_date)   Rows = SUM(revenue)
  Category Bar      Columns = SUM(revenue)        Rows = category
  Seasonal Heatmap  Columns = MONTH(sale_date)    Rows = category       Color = AVG(revenue)
  YoY Comparison    Columns = MONTH(sale_date)    Rows = SUM(revenue)   Color = YEAR(sale_date)
  Store Map         (use store name as dimension, revenue as size)

USEFUL CALCULATED FIELDS
-------------------------
  [Avg Daily Revenue]  =  SUM([revenue]) / COUNTD([sale_date])
  [Revenue Growth %]   =  (SUM([revenue]) - LOOKUP(SUM([revenue]), -1))
                           / ABS(LOOKUP(SUM([revenue]), -1))
  [Is Weekend]         =  DATEPART('weekday', [sale_date]) IN (1, 7)
"""


# ── Public API ────────────────────────────────────────────────────────────────

def generate_tableau_zip(
    daily_df:    pd.DataFrame,
    category_df: pd.DataFrame,
    product_df:  pd.DataFrame,
) -> bytes:
    """Bundle a Tableau workbook + three CSVs into an in-memory ZIP."""
    twb    = _build_twb("pharmacy_daily_sales.csv", COLS_DAILY)
    readme = _readme(datetime.now().strftime("%Y-%m-%d %H:%M"))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pharmacy_dashboard.twb",       twb)
        zf.writestr("pharmacy_daily_sales.csv",     daily_df.to_csv(index=False))
        zf.writestr("pharmacy_category_daily.csv",  category_df.to_csv(index=False))
        zf.writestr("pharmacy_product_summary.csv", product_df.to_csv(index=False))
        zf.writestr("README_tableau.txt",           readme)

    return buf.getvalue()
