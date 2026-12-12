# Run from the project root: python database/load_data.py

# Optional arguments (mostly for testing): python database/load_data.py [raw_data_folder] [output_db_file]

import csv
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw"
DB_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "database" / "olist.db"
SCHEMA = Path(__file__).resolve().parent / "schema.sql"

# table -> (csv file, {csv column -> table column}, required?)
# Olist spells "length" as "lenght" in two product columns, so we rename them.
TABLES = [
    ("customers", "olist_customers_dataset.csv", {}, True),
    ("categories", "product_category_name_translation.csv", {}, True),
    ("products", "olist_products_dataset.csv",
     {"product_name_lenght": "product_name_length",
      "product_description_lenght": "product_description_length"}, True),
    ("orders", "olist_orders_dataset.csv", {}, True),
    ("order_items", "olist_order_items_dataset.csv", {}, True),
    ("payments", "olist_order_payments_dataset.csv", {}, True),
    ("order_reviews", "olist_order_reviews_dataset.csv", {}, False),
]


def load_table(con, table, filename, rename, required):
    path = RAW_DIR / filename
    if not path.exists():
        if required:
            sys.exit(f"Missing required file: {path}")
        print(f"[skip] {filename} not found (optional)")
        return

    table_cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = [rename.get(c, c) for c in reader.fieldnames]
        use = [c for c in table_cols if c in header]
        idx = {c: header.index(c) for c in use}
        rows = []
        for raw in reader:
            values = list(raw.values())
            # empty cells become NULL instead of empty strings
            rows.append([(values[idx[c]] if values[idx[c]] != "" else None) for c in use])

    sql = f"INSERT OR IGNORE INTO {table} ({', '.join(use)}) VALUES ({', '.join('?' * len(use))})"
    con.executemany(sql, rows)
    count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"[ok]   {table:<14} {count:>8,} rows  ({len(rows):,} read from {filename})")


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute("PRAGMA foreign_keys = OFF")  # load in any order, check afterwards
    for table, filename, rename, required in TABLES:
        load_table(con, table, filename, rename, required)
    con.commit()

    bad = con.execute("PRAGMA foreign_key_check").fetchall()
    print(f"Foreign-key problems found: {len(bad)}")
    con.close()
    print("Database ready:", DB_PATH)


if __name__ == "__main__":
    main()