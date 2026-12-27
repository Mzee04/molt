"""A small, seeded retail database: the world the demo agent works in.

Five stores in five Nigerian cities, 40 products, 300 customers and about
6,000 sales in 2026. Built the same way every time from a fixed seed, so a
gold SQL answer always returns the same rows.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

SEED = 20261227

CITIES = ["Lagos", "Abuja", "Ibadan", "Port Harcourt", "Kano"]
STORES = [
    (1, "Yaba Market", "Lagos", "2021-03-01"),
    (2, "Wuse Corner", "Abuja", "2022-07-15"),
    (3, "Bodija Shop", "Ibadan", "2020-11-02"),
    (4, "GRA Stores", "Port Harcourt", "2023-01-20"),
    (5, "Sabon Gari Mart", "Kano", "2024-05-05"),
]
CATEGORIES = {
    "Groceries": ["Rice 5kg", "Beans 2kg", "Garri 4kg", "Palm Oil 1L", "Semovita 2kg",
                  "Spaghetti", "Tomato Paste", "Sugar 1kg"],
    "Drinks": ["Malt 6-pack", "Bottled Water 12", "Orange Juice 1L", "Zobo 1L",
               "Soda 6-pack", "Tea Bags 50"],
    "Household": ["Detergent 1kg", "Bleach 1L", "Toilet Roll 12", "Dish Soap",
                  "Broom", "Bucket", "Matches 10"],
    "Electronics": ["Phone Charger", "Power Bank", "Earphones", "LED Bulb",
                    "Extension Box", "Rechargeable Fan", "Torch"],
    "Personal Care": ["Body Cream", "Toothpaste", "Bar Soap", "Hair Oil",
                      "Deodorant", "Shampoo"],
    "Baby": ["Diapers 40", "Baby Wipes", "Baby Cereal", "Baby Lotion", "Feeding Bottle",
             "Baby Powder"],
}
FIRST = ["Ada", "Bola", "Chidi", "Dayo", "Emeka", "Funke", "Gbenga", "Halima", "Ife",
         "Jide", "Kemi", "Lola", "Musa", "Ngozi", "Obi", "Pelumi", "Rukayat", "Seun",
         "Tunde", "Uche", "Yemi", "Zainab", "Amaka", "Bayo", "Femi"]
LAST = ["Adeyemi", "Okafor", "Bello", "Eze", "Ibrahim", "Ogunleye", "Nwosu", "Abubakar",
        "Balogun", "Okeke", "Lawal", "Obi"]

SALES_START = date(2026, 1, 1)
SALES_END = date(2026, 12, 20)

SCHEMA = """
CREATE TABLE stores (
  store_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  city TEXT NOT NULL,
  opened_on TEXT NOT NULL            -- ISO date
);
CREATE TABLE products (
  product_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  category TEXT NOT NULL,
  unit_price INTEGER NOT NULL        -- naira
);
CREATE TABLE customers (
  customer_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  city TEXT NOT NULL,
  joined_on TEXT NOT NULL            -- ISO date
);
CREATE TABLE sales (
  sale_id INTEGER PRIMARY KEY,
  store_id INTEGER NOT NULL REFERENCES stores(store_id),
  customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
  product_id INTEGER NOT NULL REFERENCES products(product_id),
  qty INTEGER NOT NULL,
  sold_on TEXT NOT NULL,             -- ISO date
  discount REAL NOT NULL             -- fraction 0 to 0.3; revenue = qty * unit_price * (1 - discount)
);
""".strip()


def build(path: str = ":memory:") -> sqlite3.Connection:
    """Create the database. Same seed, same rows, every time."""
    rng = random.Random(SEED)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO stores VALUES (?,?,?,?)", STORES)

    pid = 0
    products = []
    for cat, names in CATEGORIES.items():
        for n in names:
            pid += 1
            base = {"Groceries": 3000, "Drinks": 1500, "Household": 1200,
                    "Electronics": 6000, "Personal Care": 1800, "Baby": 4000}[cat]
            price = int(round(base * rng.uniform(0.4, 2.2), -1))
            products.append((pid, n, cat, price))
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

    customers = []
    used = set()
    for cid in range(1, 301):
        while True:
            nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if nm not in used:
                used.add(nm)
                break
        city = rng.choice(CITIES)
        joined = date(2023, 1, 1) + timedelta(days=rng.randrange(0, 1400))
        customers.append((cid, nm, city, joined.isoformat()))
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

    by_city: dict[str, list[int]] = {}
    for c in customers:
        by_city.setdefault(c[2], []).append(c[0])
    sales = []
    sid = 0
    days = (SALES_END - SALES_START).days + 1
    for d in range(days):
        day = SALES_START + timedelta(days=d)
        for store_id, _, city, _ in STORES:
            busy = 1.35 if day.weekday() == 5 else (0.7 if day.weekday() == 6 else 1.0)
            n = int(rng.gauss(3.2 * busy, 1.1))
            for _ in range(max(0, n)):
                sid += 1
                local = rng.random() < 0.85
                cust = rng.choice(by_city[city]) if local else rng.randrange(1, 301)
                prod = products[rng.randrange(len(products))]
                qty = 1 + int(rng.expovariate(0.8))
                disc = rng.choice([0, 0, 0, 0, 0.05, 0.1, 0.15, 0.2, 0.3])
                sales.append((sid, store_id, cust, prod[0], qty, day.isoformat(), disc))
    conn.executemany("INSERT INTO sales VALUES (?,?,?,?,?,?,?)", sales)
    conn.commit()
    return conn


def schema_text() -> str:
    """The schema as the agent sees it in its prompt."""
    return SCHEMA
