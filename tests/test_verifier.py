import pytest

from molt import shopdb, verifier as v


@pytest.fixture(scope="module")
def conn():
    return shopdb.build()


@pytest.mark.parametrize("text,want", [
    ("```sql\nSELECT 1\n```", "SELECT 1"),
    ("Sure! ```SQL\nwith a as (select 1) select * from a;\n```", "with a as (select 1) select * from a"),
    ("SELECT 2; DROP TABLE sales", "SELECT 2"),
    ("The answer is 42.", None),
    ("", None),
])
def test_extract_sql(text, want):
    assert v.extract_sql(text) == want


@pytest.mark.parametrize("sql", ["DELETE FROM sales", "PRAGMA table_info(sales)", "UPDATE sales SET qty = 0",
                                 "SELECT 1 FROM sales; DROP TABLE sales", "ATTACH 'x.db' AS x"])
def test_refuses_writes(conn, sql):
    assert v.check(conn, sql).reason == "unsafe"
    assert conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0] > 0


def test_authorizer_blocks_writes_even_past_the_text_filter(conn):
    rows, err, _ = v.run(conn, "INSERT INTO stores VALUES (9, 'x', 'y', 'z')")
    assert rows is None and "not authorized" in err
    assert conn.execute("SELECT COUNT(*) FROM stores").fetchone()[0] == 5


def test_timeout(conn):
    r = v.check(conn, "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r")
    assert r.reason == "timeout" and not r.passed


def test_sql_error_and_empty(conn):
    assert v.check(conn, "SELECT nope FROM sales").reason == "sql_error"
    assert v.check(conn, "SELECT * FROM sales WHERE qty < 0").reason == "empty"
    assert v.check(conn, "SELECT MAX(qty) FROM sales WHERE qty < 0").reason == "empty"


def test_gold_comparison(conn):
    gold = [(3,), (1,), (2,)]
    assert v.check(conn, "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3", gold_rows=gold).passed
    r = v.check(conn, "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3", gold_rows=gold, ordered=True)
    assert r.reason == "wrong_result"
    assert v.check(conn, "SELECT 2.004", gold_rows=[(2.0,)]).passed
    assert v.check(conn, "SELECT 10.0", gold_rows=[(10,)]).passed
    assert not v.check(conn, "SELECT 2.02", gold_rows=[(2.0,)]).passed
    assert v.check(conn, "SELECT 1", gold_rows=[(1,)]).source == v.GOLD


def test_teacher_agreement_is_labelled(conn):
    r = v.check(conn, "SELECT 5", reference_rows=[(6,)])
    assert r.reason == "mismatch" and r.source == v.TEACHER
    assert v.check(conn, "SELECT 5").source == v.EXEC_ONLY


def test_replace_function_is_allowed_but_replace_statement_is_not(conn):
    assert v.is_safe("SELECT replace(name, 'a', 'b') FROM stores")
    assert not v.is_safe("REPLACE INTO stores VALUES (9, 'a', 'b', 'c')")
