"""Questions with known answers.

Every question comes from a template family with a hand-written gold query,
so a verdict on these cases is a fact about the database, not a model's
opinion. The split into training and held-out cases is fixed by a hash of the
question id, and two whole families are kept out of training altogether so the
gate can also check that a new model did not get worse at things it never
practised.

The trainable families are realistic business-analytics questions (medians,
top-N per group, window ranking, period-over-period growth, regular-customer
revenue, concentration among top customers) that a small model often gets
wrong while a large model usually gets right. Every question states its
rounding, tie-breaking and output shape, and both models see the same prompt.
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
BASE = "FROM sales s JOIN products p ON p.product_id = s.product_id JOIN stores st ON st.store_id = s.store_id"
BASKET = "A basket is all sales rows by the same customer at the same store on the same day."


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
        return bucket_for(self.id, 0)


def bucket_for(case_id: str, vintage: int = 0) -> int:
    """Held-out membership for one exam vintage. Vintage 0 is the original split."""
    key = case_id if vintage == 0 else f"v{vintage}|{case_id}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100


def _cid(family: str, *params) -> str:
    raw = family + "|" + "|".join(str(p) for p in params)
    return family + "-" + hashlib.sha256(raw.encode()).hexdigest()[:10]


def _q(s: str) -> str:
    return s.replace("'", "''")


def _poss(name: str) -> str:
    """Possessive form: "GRA Stores' revenue", "Yaba Market's revenue"."""
    return name + ("'" if name.endswith("s") else "'s")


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

    # Median customer spend at a store in a quarter.
    for city, (qn, a, b) in itertools.product(cities, QUARTERS[:3]):
        cases.append(Case(_cid("median_spend", city, qn), "median_spend",
            f"Among customers who bought at the {city} store in {qn} 2026, what was the median of each customer's "
            f"total revenue at that store in {qn} 2026, in naira, to 2 decimal places? If the number of such customers "
            f"is even, the median is the average of the two middle values.",
            f"WITH t AS (SELECT s.customer_id, SUM({REV}) v {BASE} WHERE st.city = '{city}' AND s.sold_on >= '{a}' "
            f"AND s.sold_on < '{b}' GROUP BY s.customer_id), "
            f"o AS (SELECT v, ROW_NUMBER() OVER (ORDER BY v) rn, COUNT(*) OVER () n FROM t) "
            f"SELECT ROUND(AVG(v), 2) FROM o WHERE rn IN ((n+1)/2, (n+2)/2)",
            tags=("join", "discount", "median", "window")))

    # Revenue from customers who bought in every month of a quarter.
    for (sname, _), (qn, a, b) in itertools.product(stores, QUARTERS):
        cases.append(Case(_cid("quarter_regulars_revenue", sname, qn), "quarter_regulars_revenue",
            f"What was the total revenue at {sname} in {qn} 2026 from customers who bought at {sname} in each of the "
            f"three calendar months of {qn} 2026, in naira, rounded to the nearest naira?",
            f"WITH reg AS (SELECT s.customer_id {BASE} WHERE st.name = '{_q(sname)}' AND s.sold_on >= '{a}' "
            f"AND s.sold_on < '{b}' GROUP BY s.customer_id HAVING COUNT(DISTINCT substr(s.sold_on,1,7)) = 3) "
            f"SELECT ROUND(SUM({REV})) {BASE} WHERE st.name = '{_q(sname)}' AND s.sold_on >= '{a}' AND s.sold_on < '{b}' "
            f"AND s.customer_id IN (SELECT customer_id FROM reg)",
            tags=("join", "discount", "group", "having", "subquery")))

    # Top product per store (top-1 per group).
    for mname, m in MONTHS:
        cases.append(Case(_cid("top_per_store", m), "top_per_store",
            f"For each store, which product earned the most revenue at that store in {mname} 2026? Return one row per "
            f"store with the store name and the product name, ordered by store name. If products tie on revenue within "
            f"a store, pick the product name that comes first alphabetically.",
            f"WITH r AS (SELECT st.name sn, p.name pn, SUM({REV}) rev {BASE} WHERE substr(s.sold_on,1,7) = '{m}' "
            f"GROUP BY st.store_id, p.product_id), "
            f"k AS (SELECT sn, pn, ROW_NUMBER() OVER (PARTITION BY sn ORDER BY rev DESC, pn) rn FROM r) "
            f"SELECT sn, pn FROM k WHERE rn = 1 ORDER BY sn",
            ordered=True, tags=("join", "discount", "window", "top_n_per_group")))

    # Rank of a category within a store (DENSE_RANK).
    for (sname, _), (qn, a, b), cat in itertools.product(stores, QUARTERS, cats[::2]):
        cases.append(Case(_cid("category_rank_in_store", sname, qn, cat), "category_rank_in_store",
            f"At {sname} in {qn} 2026, rank the product categories by revenue from highest to lowest, giving 1 to the "
            f"highest. Categories with equal revenue share the same rank and the next rank continues without gaps "
            f"(for example 1, 2, 2, 3). What rank did {cat} have?",
            f"WITH r AS (SELECT p.category cat, SUM({REV}) rev {BASE} WHERE st.name = '{_q(sname)}' "
            f"AND s.sold_on >= '{a}' AND s.sold_on < '{b}' GROUP BY p.category), "
            f"k AS (SELECT cat, DENSE_RANK() OVER (ORDER BY rev DESC) rk FROM r) SELECT rk FROM k WHERE cat = '{_q(cat)}'",
            tags=("join", "discount", "window", "rank")))

    # Revenue concentration: top 3 customers.
    for (sname, _), (qn, a, b) in itertools.product(stores, QUARTERS):
        cases.append(Case(_cid("top3_customer_share", sname, qn), "top3_customer_share",
            f"What percentage of {_poss(sname)} revenue in {qn} 2026 came from its 3 highest-spending customers there "
            f"in {qn} 2026, to 1 decimal place? A customer's spending is their total revenue at that store in that quarter.",
            f"WITH t AS (SELECT s.customer_id, SUM({REV}) v {BASE} WHERE st.name = '{_q(sname)}' AND s.sold_on >= '{a}' "
            f"AND s.sold_on < '{b}' GROUP BY s.customer_id) "
            f"SELECT ROUND(100.0 * (SELECT SUM(v) FROM (SELECT v FROM t ORDER BY v DESC LIMIT 3)) / SUM(v), 1) FROM t",
            tags=("join", "discount", "group", "top_n", "share")))

    # Median basket value.
    for (sname, _), (qn, a, b) in itertools.product(stores, QUARTERS):
        cases.append(Case(_cid("median_basket", sname, qn), "median_basket",
            f"{BASKET} What was the median basket revenue at {sname} in {qn} 2026, in naira, to 2 decimal places? "
            f"If the number of baskets is even, the median is the average of the two middle values.",
            f"WITH t AS (SELECT SUM({REV}) v {BASE} WHERE st.name = '{_q(sname)}' AND s.sold_on >= '{a}' "
            f"AND s.sold_on < '{b}' GROUP BY s.customer_id, s.sold_on), "
            f"o AS (SELECT v, ROW_NUMBER() OVER (ORDER BY v) rn, COUNT(*) OVER () n FROM t) "
            f"SELECT ROUND(AVG(v), 2) FROM o WHERE rn IN ((n+1)/2, (n+2)/2)",
            tags=("join", "discount", "basket", "median")))

    # Month-over-month growth of a category (LAG).
    for cat, i in itertools.product(cats, range(1, 11)):
        pm, (mn, m) = MONTHS[i - 1][0], MONTHS[i]
        cases.append(Case(_cid("category_mom", cat, m), "category_mom",
            f"By what percentage did {cat} revenue across all stores change from {pm} to {mn} 2026, to 1 decimal place? "
            f"Compute (later month minus earlier month) / earlier month, times 100.",
            f"WITH m AS (SELECT substr(s.sold_on,1,7) mo, SUM({REV}) r FROM sales s JOIN products p "
            f"ON p.product_id = s.product_id WHERE p.category = '{_q(cat)}' GROUP BY mo), "
            f"g AS (SELECT mo, 100.0 * (r - LAG(r) OVER (ORDER BY mo)) / LAG(r) OVER (ORDER BY mo) ch FROM m) "
            f"SELECT ROUND(ch, 1) FROM g WHERE mo = '{m}'",
            tags=("join", "discount", "window", "growth")))

    # Month-over-month growth of a store (LAG).
    for (sname, _), i in itertools.product(stores, range(1, 11)):
        pm, (mn, m) = MONTHS[i - 1][0], MONTHS[i]
        cases.append(Case(_cid("mom_growth", sname, m), "mom_growth",
            f"By what percentage did revenue at {sname} change from {pm} to {mn} 2026, to 1 decimal place? "
            f"Use (this month minus previous month) / previous month, times 100.",
            f"WITH m AS (SELECT substr(s.sold_on,1,7) mo, SUM({REV}) r {BASE} WHERE st.name = '{_q(sname)}' GROUP BY mo), "
            f"g AS (SELECT mo, 100.0 * (r - LAG(r) OVER (ORDER BY mo)) / LAG(r) OVER (ORDER BY mo) ch FROM m) "
            f"SELECT ROUND(ch, 1) FROM g WHERE mo = '{m}'",
            tags=("join", "discount", "window", "growth")))

    # Share of revenue from returning customers.
    for (sname, _), (mname, m) in itertools.product(stores, MONTHS[2:]):
        cases.append(Case(_cid("returning_share", sname, m), "returning_share",
            f"What percentage of the revenue at {sname} in {mname} 2026 came from customers who had already bought "
            f"from {sname} before {mname} 2026, to 1 decimal place?",
            f"SELECT ROUND(100.0 * SUM(CASE WHEN EXISTS (SELECT 1 FROM sales x WHERE x.customer_id = s.customer_id "
            f"AND x.store_id = s.store_id AND substr(x.sold_on,1,7) < '{m}') THEN {REV} ELSE 0 END) / SUM({REV}), 1) "
            f"{BASE} WHERE st.name = '{_q(sname)}' AND substr(s.sold_on,1,7) = '{m}'",
            tags=("join", "discount", "correlated_subquery", "share")))

    # ---- never-trained families (unchanged from v0.1) ----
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
    qs = [c.question for c in cases]
    assert len(qs) == len(set(qs)), "duplicate questions"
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


def split(cases: list[Case], vintage: int = 0) -> Split:
    train, heldout, unseen = [], [], []
    for c in cases:
        if c.family in UNSEEN_FAMILIES:
            unseen.append(c)
        elif bucket_for(c.id, vintage) < HELDOUT_PERCENT:
            heldout.append(c)
        else:
            train.append(c)
    return Split(train, heldout, unseen)


def used_vintages(vintage: int = 0) -> tuple[int, ...]:
    """Every holdout vintage from the original exam through the current one.

    A later retrain draws a fresh held-out set. Earlier vintages stay exam
    questions: they must not return to traffic or training after the next look.
    """
    return tuple(range(max(0, int(vintage)) + 1))


def exam_cases(cases: list[Case], vintages: list[int] | tuple[int, ...] = (0,)) -> list[Case]:
    """Held-out cases from every listed vintage, plus the never-trained families."""
    seen: set[str] = set()
    out: list[Case] = []
    unseen = [c for c in cases if c.family in UNSEEN_FAMILIES]
    for c in unseen:
        seen.add(c.id)
        out.append(c)
    for v in vintages:
        for c in split(cases, v).heldout:
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
    return out


def serving_split(cases: list[Case], vintage: int = 0) -> Split:
    """Traffic excludes every exam question from vintage 0 and the current vintage.

    A later retrain draws a fresh held-out set. Those questions, and the original
    held-out set kept as a second vintage, must stay out of training.
    """
    vintages = used_vintages(vintage)
    exam_ids = {c.id for c in exam_cases(cases, vintages)}
    train = [c for c in cases if c.id not in exam_ids and c.family not in UNSEEN_FAMILIES]
    current = split(cases, vintage)
    return Split(train, current.heldout, current.unseen)


def families(cases: list[Case]) -> list[str]:
    seen: list[str] = []
    for c in cases:
        if c.family not in seen:
            seen.append(c.family)
    return seen
