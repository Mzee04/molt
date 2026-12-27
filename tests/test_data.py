import hashlib

from molt import shopdb, workload


def _digest(conn):
    h = hashlib.sha256()
    for t in ("stores", "products", "customers", "sales"):
        for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1"):
            h.update(repr(r).encode())
    return h.hexdigest()


def test_database_is_identical_every_build():
    assert _digest(shopdb.build()) == _digest(shopdb.build())


def test_database_shape():
    c = shopdb.build()
    assert c.execute("SELECT COUNT(*) FROM stores").fetchone()[0] == 5
    assert c.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 40
    assert c.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 300
    n = c.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    assert 4000 < n < 6000
    lo, hi = c.execute("SELECT MIN(discount), MAX(discount) FROM sales").fetchone()
    assert lo == 0 and hi <= 0.3
    assert c.execute("SELECT COUNT(DISTINCT name) FROM customers").fetchone()[0] == 300


def test_every_gold_query_returns_an_answer():
    c = shopdb.build()
    for case in workload.generate(c):
        rows = c.execute(case.gold_sql).fetchall()
        assert rows and rows[0][0] is not None, case.question


def test_case_ids_unique_and_stable():
    a = [x.id for x in workload.generate()]
    b = [x.id for x in workload.generate()]
    assert a == b and len(a) == len(set(a)) and len(a) > 300


def test_split_is_disjoint_and_keeps_two_families_out_of_training():
    sp = workload.split(workload.generate())
    tr, ho, un = ({c.id for c in s} for s in (sp.train, sp.heldout, sp.unseen))
    assert not (tr & ho) and not (tr & un) and not (ho & un)
    assert {c.family for c in sp.unseen} == set(workload.UNSEEN_FAMILIES)
    assert not ({c.family for c in sp.train} & set(workload.UNSEEN_FAMILIES))
    assert {c.family for c in sp.heldout} <= {c.family for c in sp.train}
    assert 0.2 < len(ho) / (len(ho) + len(tr)) < 0.4
