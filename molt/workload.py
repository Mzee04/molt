"""Questions with known answers.

Every question comes from a template family with a hand-written gold query,
so a verdict on these cases is a fact about the database, not a model's
opinion. The split into training and held-out cases is fixed by a hash of the
question id, and two whole families are kept out of training altogether so the
gate can also check that a new model did not get worse at things it never
practised.
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field

from . import shopdb

MONTHS = [("January", "2026-01"), ("February", "2026-02"), ("March", "2026-03"),
          ("April", "2026-04"), ("May", "2026-05"), ("June", "2026-06"),
          ("July", "2026-07"), ("August", "2026-08"), ("September", "2026-09"),
          ("October", "2026-10"), ("November", "2026-11")]
QUARTERS = [("Q1", "2026-01-01", "2026-04-01"), ("Q2", "2026-04-01", "2026-07-01"),
            ("Q3", "2026-07-01", "2026-10-01"), ("Q4", "2026-10-01", "2027-01-01")]
REV = "s.qty * p.unit_price * (1 - s.discount)"


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    question: str
    gold_sql: str
    ordered: bool = False          # compare rows in order (gold has ORDER BY ... LIMIT)
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def bucket(self) -> int:
        return int(hashlib.sha256(self.id.encode()).hexdigest()[:8], 16) % 100


def _cid(family: str, *params) -> str:
    raw = family + "|" + "|".join(str(p) for p in params)
    return family + "-" + hashlib.sha256(raw.encode()).hexdigest()[:10]


def _q(s: str) -> str:
    return s.replace("'", "''")


def _store_names():
    return [(s[1], s[2]) for s in shopdb.STORES]


def _customer_names(conn, limit=60):
    rows = conn.execute("SELECT name FROM customers ORDER BY customer_id LIMIT ?", (limit,))
    return [r[0] for r in rows]


def generate(conn=None) -> list[Case]:
    """All cases, in a stable order."""
    conn = conn or shopdb.build()
    cases: list[Case] = []
    cities = shopdb.CITIES
    cats = list(shopdb.CATEGORIES)
    stores = _store_names()
    names = _customer_names(conn)

    for (city, (mname, m)) in itertools.product(cities, MONTHS):
        cases.append(Case(_cid("city_revenue", city, m), "city_revenue",
            f"What was total revenue at the {city} store in {mname} 2026, in naira, rounded to the nearest naira?",
            f"SELECT ROUND(SUM({REV})) FROM sales s JOIN products p ON p.product_id = s.product_id "
            f"JOIN stores st ON st.store_id = s.store_id WHERE st.city = '{city}' AND substr(s.sold_on,1,7) = '{m}'",
            tags=("join", "discount", "date")))

    for (cat, (qn, a, b)) in itertools.product(cats, QUARTERS):
        cases.append(Case(_cid("top_product", cat, qn), "top_product",
            f"Which {cat} product sold the most units in {qn} 2026?",
            f"SELECT p.name FROM sales s JOIN products p ON p.product_id = s.product_id "
            f"WHERE p.category = '{_q(cat)}' AND s.sold_on >= '{a}' AND s.sold_on < '{b}' "
            f"GROUP BY p.product_id ORDER BY SUM(s.qty) DESC, p.name LIMIT 1",
            ordered=True, tags=("join", "group", "date")))

    for (city, year) in itertools.product(cities, [2024, 2025, 2026]):
        cases.append(Case(_cid("customers_joined", city, year), "customers_joined",
            f"How many customers from {city} joined before {year}?",
            f"SELECT COUNT(*) FROM customers WHERE city = '{city}' AND joined_on < '{year}-01-01'",
            tags=("date",)))

    for (sname, _), (mname, m) in itertools.product(stores, MONTHS):
        cases.append(Case(_cid("avg_qty", sname, m), "avg_qty",
            f"What was the average quantity per sale at {sname} in {mname} 2026, to 2 decimal places?",
            f"SELECT ROUND(AVG(s.qty), 2) FROM sales s JOIN stores st ON st.store_id = s.store_id "
            f"WHERE st.name = '{_q(sname)}' AND substr(s.sold_on,1,7) = '{m}'",
            tags=("join", "date")))

    for (mname, m) in MONTHS:
        cases.append(Case(_cid("best_store", m), "best_store",
            f"Which store had the highest revenue in {mname} 2026?",
            f"SELECT st.name FROM sales s JOIN products p ON p.product_id = s.product_id "
            f"JOIN stores st ON st.store_id = s.store_id WHERE substr(s.sold_on,1,7) = '{m}' "
            f"GROUP BY st.store_id ORDER BY SUM({REV}) DESC LIMIT 1",
            ordered=True, tags=("join", "discount", "group", "date")))

    for (sname, _), n in itertools.product(stores, [3, 5, 8, 12]):
        cases.append(Case(_cid("repeat_buyers", sname, n), "repeat_buyers",
            f"How many customers bought from {sname} more than {n} times in 2026?",
            f"SELECT COUNT(*) FROM (SELECT s.customer_id FROM sales s JOIN stores st ON st.store_id = s.store_id "
            f"WHERE st.name = '{_q(sname)}' GROUP BY s.customer_id HAVING COUNT(*) > {n})",
            tags=("join", "group", "having")))

    for (cat, (mname, m)) in itertools.product(cats, MONTHS[::2]):
        cases.append(Case(_cid("category_share", cat, m), "category_share",
            f"What percentage of {mname} 2026 revenue came from {cat}, to 1 decimal place?",
            f"SELECT ROUND(100.0 * SUM(CASE WHEN p.category = '{_q(cat)}' THEN {REV} ELSE 0 END) / SUM({REV}), 1) "
            f"FROM sales s JOIN products p ON p.product_id = s.product_id WHERE substr(s.sold_on,1,7) = '{m}'",
            tags=("join", "discount", "case", "date")))

    for (city, pct) in itertools.product(cities, [5, 10, 15, 20]):
        cases.append(Case(_cid("discounted_sales", city, pct), "discounted_sales",
            f"How many sales at the {city} store had a discount above {pct}%?",
            f"SELECT COUNT(*) FROM sales s JOIN stores st ON st.store_id = s.store_id "
            f"WHERE st.city = '{city}' AND s.discount > {pct / 100}",
            tags=("join", "units")))

    pairs = [(MONTHS[i], MONTHS[i + 1]) for i in range(0, len(MONTHS) - 1, 2)]
    for (sname, _), ((m1n, m1), (m2n, m2)) in itertools.product(stores, pairs):
        cases.append(Case(_cid("mom_change", sname, m1, m2), "mom_change",
            f"By how many naira did revenue at {sname} change from {m1n} to {m2n} 2026 (later minus earlier, rounded)?",
            f"SELECT ROUND(SUM(CASE WHEN substr(s.sold_on,1,7) = '{m2}' THEN {REV} ELSE 0 END) - "
            f"SUM(CASE WHEN substr(s.sold_on,1,7) = '{m1}' THEN {REV} ELSE 0 END)) "
            f"FROM sales s JOIN products p ON p.product_id = s.product_id JOIN stores st ON st.store_id = s.store_id "
            f"WHERE st.name = '{_q(sname)}'",
            tags=("join", "discount", "case", "date")))

    for nm in names[:40]:
        cases.append(Case(_cid("first_purchase", nm), "first_purchase",
            f"On what date did {nm} make their first purchase?",
            f"SELECT MIN(s.sold_on) FROM sales s JOIN customers c ON c.customer_id = s.customer_id WHERE c.name = '{_q(nm)}'",
            tags=("join",)))

    for city in cities:
        cases.append(Case(_cid("busiest_weekday", city), "busiest_weekday",
            f"Which day of the week had the most sales at the {city} store? Answer with the day name.",
            "SELECT CASE strftime('%w', s.sold_on) WHEN '0' THEN 'Sunday' WHEN '1' THEN 'Monday' "
            "WHEN '2' THEN 'Tuesday' WHEN '3' THEN 'Wednesday' WHEN '4' THEN 'Thursday' WHEN '5' THEN 'Friday' "
            f"ELSE 'Saturday' END AS d FROM sales s JOIN stores st ON st.store_id = s.store_id WHERE st.city = '{city}' "
            "GROUP BY d ORDER BY COUNT(*) DESC LIMIT 1",
            ordered=True, tags=("join", "group", "date_fn")))

    for nm in names[20:60]:
        cases.append(Case(_cid("distinct_products", nm), "distinct_products",
            f"How many different products has {nm} bought?",
            f"SELECT COUNT(DISTINCT s.product_id) FROM sales s JOIN customers c ON c.customer_id = s.customer_id "
            f"WHERE c.name = '{_q(nm)}'",
            tags=("join", "distinct")))

    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    return cases


# Two families never appear in training. The gate checks the new model is no
# worse on them (a regression check), separate from the main held-out test.
UNSEEN_FAMILIES = frozenset({"busiest_weekday", "distinct_products"})
HELDOUT_PERCENT = 30


@dataclass(frozen=True)
class Split:
    train: list[Case]          # traffic the agent serves; its mistakes may be trained on
    heldout: list[Case]        # same families, never trained on: the main gate test
    unseen: list[Case]         # families never trained on: the regression check


def split(cases: list[Case]) -> Split:
    train, heldout, unseen = [], [], []
    for c in cases:
        if c.family in UNSEEN_FAMILIES:
            unseen.append(c)
        elif c.bucket < HELDOUT_PERCENT:
            heldout.append(c)
        else:
            train.append(c)
    return Split(train, heldout, unseen)


def families(cases: list[Case]) -> list[str]:
    seen: list[str] = []
    for c in cases:
        if c.family not in seen:
            seen.append(c.family)
    return seen
