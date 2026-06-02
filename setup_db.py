"""Run once to create and populate the SQLite pharmacy database."""
import os
import sqlite3
import numpy as np
from datetime import datetime, timedelta

STORES = [
    (1, "Downtown Pharmacy", "Downtown"),
    (2, "Westside Pharmacy", "West District"),
    (3, "North Medical Center", "North Side"),
]

PRODUCTS = [
    (1,  "Ibuprofen 200mg",       "Pain Relief",    8.99,  100, "PharmaCorp"),
    (2,  "Acetaminophen 500mg",   "Pain Relief",    9.49,  120, "MedSupply"),
    (3,  "Aspirin 325mg",         "Pain Relief",    6.99,   80, "PharmaCorp"),
    (4,  "Amoxicillin 500mg",     "Antibiotics",   15.99,   60, "BioPharm"),
    (5,  "Azithromycin 250mg",    "Antibiotics",   24.99,   40, "BioPharm"),
    (6,  "Vitamin C 1000mg",      "Vitamins",      12.99,  150, "NutriPlus"),
    (7,  "Vitamin D3 5000IU",     "Vitamins",      14.99,  130, "NutriPlus"),
    (8,  "Multivitamin Daily",    "Vitamins",      19.99,  100, "NutriPlus"),
    (9,  "DayQuil Liquid",        "Cold & Flu",    11.99,   90, "PharmaCorp"),
    (10, "NyQuil Liquid",         "Cold & Flu",    12.99,   90, "PharmaCorp"),
    (11, "Lisinopril 10mg",       "Cardiovascular",18.99,   50, "CardioMed"),
    (12, "Metoprolol 25mg",       "Cardiovascular",22.99,   45, "CardioMed"),
    (13, "Atorvastatin 20mg",     "Cardiovascular",29.99,   40, "CardioMed"),
    (14, "Metformin 500mg",       "Diabetes",      16.99,   55, "DiabeCare"),
    (15, "Insulin Regular",       "Diabetes",      89.99,   30, "DiabeCare"),
    (16, "Sertraline 50mg",       "Mental Health", 21.99,   35, "MindPharma"),
    (17, "Alprazolam 0.5mg",      "Mental Health", 18.99,   30, "MindPharma"),
    (18, "Hydrocortisone Cream",  "Topical",        7.99,   70, "DermaCare"),
    (19, "Neosporin 1oz",         "Topical",        9.99,   80, "DermaCare"),
    (20, "Loratadine 10mg",       "Allergy",       13.99,   85, "AllergyRx"),
]

BASE_QTY = {
    "Pain Relief": 15, "Antibiotics": 8,  "Vitamins": 20,
    "Cold & Flu": 12,  "Cardiovascular": 10, "Diabetes": 8,
    "Mental Health": 6, "Topical": 10, "Allergy": 14,
}

# month -> multiplier (omitted months default to 1.0)
SEASONAL = {
    "Cold & Flu":    {12: 2.5, 1: 2.5, 2: 2.0, 6: 1.5, 7: 1.5, 8: 1.4},
    "Allergy":       {3: 2.2, 4: 2.5, 5: 2.2, 8: 1.8, 9: 1.6},
    "Vitamins":      {1: 2.0, 11: 1.5, 12: 1.5},
    "Pain Relief":   {7: 1.2, 8: 1.2},
}


def create_database(db_path: str) -> int:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    c.executescript("""
        CREATE TABLE stores (
            store_id  INTEGER PRIMARY KEY,
            name      TEXT    NOT NULL,
            location  TEXT    NOT NULL
        );

        CREATE TABLE products (
            product_id    INTEGER PRIMARY KEY,
            name          TEXT    NOT NULL,
            category      TEXT    NOT NULL,
            unit_price    REAL    NOT NULL,
            reorder_point INTEGER NOT NULL,
            supplier      TEXT    NOT NULL
        );

        CREATE TABLE sales (
            sale_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            store_id   INTEGER NOT NULL,
            sale_date  TEXT    NOT NULL,
            quantity   INTEGER NOT NULL,
            revenue    REAL    NOT NULL,
            FOREIGN KEY (product_id) REFERENCES products(product_id),
            FOREIGN KEY (store_id)   REFERENCES stores(store_id)
        );

        CREATE INDEX idx_sales_date    ON sales(sale_date);
        CREATE INDEX idx_sales_product ON sales(product_id);
        CREATE INDEX idx_sales_store   ON sales(store_id);
    """)

    c.executemany("INSERT INTO stores   VALUES (?, ?, ?)",          STORES)
    c.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)", PRODUCTS)

    np.random.seed(42)
    start = datetime(2023, 1, 1)
    end   = datetime(2024, 12, 31)

    records = []
    d = start
    while d <= end:
        month      = d.month
        is_weekend = d.weekday() >= 5
        trend      = 1.0 + 0.00008 * (d - start).days

        for pid, name, cat, price, reorder, supplier in PRODUCTS:
            for sid in [1, 2, 3]:
                base     = BASE_QTY.get(cat, 10)
                seasonal = SEASONAL.get(cat, {}).get(month, 1.0)
                adj      = base * seasonal * (0.7 if is_weekend else 1.0) * trend
                qty      = max(0, int(np.random.poisson(adj)))
                if qty > 0:
                    rev = round(qty * price * np.random.uniform(0.97, 1.03), 2)
                    records.append((pid, sid, d.strftime("%Y-%m-%d"), qty, rev))
        d += timedelta(days=1)

    c.executemany(
        "INSERT INTO sales (product_id, store_id, sale_date, quantity, revenue) VALUES (?,?,?,?,?)",
        records,
    )
    conn.commit()
    conn.close()
    return len(records)


if __name__ == "__main__":
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pharmacy_sales.db")
    n = create_database(db_path)
    print(f"Database created: {db_path}")
    print(f"Total sales records: {n:,}")
