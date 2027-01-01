"""Run a model's SQL safely and decide pass or fail.

The verdict is computed, not judged: the query either runs and returns the
same rows as the gold query, or it does not. When there is no gold query (a
question someone typed), the best available check is whether the query runs,
returns rows, and agrees with the big model's answer; that weaker verdict is
labelled as such everywhere it shows up.
"""

from __future__ import annotations

import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field

MAX_ROWS = 200
TIMEOUT_S = 2.0

_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)
_START = re.compile(r"\b(SELECT|WITH)\b", re.I)
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b"
    r"|\bREPLACE\b(?!\s*\()", re.I)

# Verdict sources, from strongest to weakest.
GOLD = "gold"                  # compared with a hand-written gold query
TEACHER = "teacher_agreement"  # compared with the big model's answer (no gold available)
EXEC_ONLY = "runs_only"        # only checked that the query runs and returns rows


@dataclass
class Verdict:
    passed: bool
    reason: str                       # ok | no_sql | unsafe | sql_error | timeout | empty | wrong_result | mismatch
    source: str
    rows: list | None = None
    error: str | None = None
    ms: float = 0.0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "reason": self.reason, "source": self.source,
                "rows": (self.rows or [])[:10], "error": self.error, "ms": round(self.ms, 1)}


def extract_sql(text: str) -> str | None:
    """Pull one SQL statement out of a model's reply."""
    if not text:
        return None
    m = _FENCE.search(text)
    body = m.group(1) if m else text
    s = _START.search(body)
    if not s:
        return None
    sql = body[s.start():].strip()
    # keep only the first statement
    sql = sql.split(";")[0].strip()
    return sql or None


def is_safe(sql: str) -> bool:
    return bool(sql) and _START.match(sql.lstrip()) is not None and not _FORBIDDEN.search(sql)


def _authorizer(action, *_):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    # SQLITE_RECURSIVE exists on newer builds; allow CTEs
    rec = getattr(sqlite3, "SQLITE_RECURSIVE", None)
    if rec is not None:
        allowed.add(rec)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def _allow_all_authorizer(*_):
    return sqlite3.SQLITE_OK


def clear_authorizer(conn: sqlite3.Connection) -> None:
    """Drop the read-only authorizer.

    Python 3.10's sqlite3.set_authorizer(None) does not restore the connection:
    later statements fail with "not authorized". An allow-all callback does.
    """
    if sys.version_info < (3, 11):
        conn.set_authorizer(_allow_all_authorizer)
    else:
        conn.set_authorizer(None)


def run(conn: sqlite3.Connection, sql: str, timeout_s: float = TIMEOUT_S):
    """Execute read-only with a time limit. Returns (rows, error, ms)."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    conn.set_authorizer(_authorizer)
    conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        return [tuple(r) for r in rows], None, (time.perf_counter() - t0) * 1000
    except sqlite3.OperationalError as e:
        msg = str(e)
        if "interrupted" in msg:
            return None, "timeout", (time.perf_counter() - t0) * 1000
        return None, msg, (time.perf_counter() - t0) * 1000
    except sqlite3.DatabaseError as e:
        return None, str(e), (time.perf_counter() - t0) * 1000
    finally:
        conn.set_progress_handler(None, 0)
        clear_authorizer(conn)


def _norm_cell(v):
    if isinstance(v, float):
        if v.is_integer():
            return int(v)
        return round(v, 2)
    if isinstance(v, str):
        return v.strip()
    return v


def normalise(rows: list, ordered: bool) -> list:
    out = [tuple(_norm_cell(c) for c in r) for r in rows]
    return out if ordered else sorted(out, key=repr)


def same_result(a: list, b: list, ordered: bool) -> bool:
    return normalise(a, ordered) == normalise(b, ordered)


def check(conn, sql: str | None, *, gold_rows: list | None = None, ordered: bool = False,
          reference_rows: list | None = None) -> Verdict:
    """Verdict for one query. Give gold_rows when known, else reference_rows from the big model."""
    source = GOLD if gold_rows is not None else (TEACHER if reference_rows is not None else EXEC_ONLY)
    if not sql:
        return Verdict(False, "no_sql", source)
    if not is_safe(sql):
        return Verdict(False, "unsafe", source, error="only one read-only SELECT is allowed")
    rows, err, ms = run(conn, sql)
    if err == "timeout":
        return Verdict(False, "timeout", source, error=err, ms=ms)
    if err:
        return Verdict(False, "sql_error", source, error=err, ms=ms)
    if not rows or all(all(c is None for c in r) for r in rows):
        return Verdict(False, "empty", source, rows=rows, ms=ms)
    if gold_rows is not None:
        ok = same_result(rows, gold_rows, ordered)
        return Verdict(ok, "ok" if ok else "wrong_result", source, rows=rows, ms=ms)
    if reference_rows is not None:
        ok = same_result(rows, reference_rows, ordered)
        return Verdict(ok, "ok" if ok else "mismatch", source, rows=rows, ms=ms)
    return Verdict(True, "ok", source, rows=rows, ms=ms)
