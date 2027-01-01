"""Molt's memory: every call, every mistake, every training run and decision.

One SQLite file (or memory, for tests). The training batch, the gate report
and the rollback all read from here, so the state survives a restart.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time

DDL = """
CREATE TABLE IF NOT EXISTS traces (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, case_id TEXT, family TEXT, question TEXT,
  route TEXT, model TEXT, passed INTEGER, reason TEXT, verdict_source TEXT,
  cost REAL, teacher_cost REAL, mode TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS mistakes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, trace_id INTEGER, case_id TEXT, family TEXT,
  question TEXT, student_model TEXT, student_sql TEXT, fix_sql TEXT, reason TEXT,
  verdict_source TEXT, run_id TEXT);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS replay (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, case_id TEXT, family TEXT,
  question TEXT UNIQUE, sql TEXT, model TEXT);
CREATE TABLE IF NOT EXISTS registry (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, decision TEXT, candidate TEXT,
  incumbent TEXT, run_id TEXT, dataset_id TEXT, vintage INTEGER, legacy_vintage INTEGER,
  looks_used INTEGER, alpha_used REAL, mistake_ids TEXT, families TEXT,
  training_rows TEXT, report TEXT);
"""


class Store:
    def __init__(self, path: str = ":memory:", clock=time.time):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL)
        self.lock = threading.RLock()
        self.clock = clock

    # traces
    def add_trace(self, **t) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO traces (ts, case_id, family, question, route, model, passed, reason, verdict_source,"
                " cost, teacher_cost, mode, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.clock(), t.get("case_id"), t.get("family"), t["question"], t["route"], t["model"],
                 int(t["passed"]), t["reason"], t["verdict_source"], t.get("cost"), t.get("teacher_cost"),
                 t["mode"], json.dumps(t.get("detail", {}), default=str)))
            self.conn.commit()
            return cur.lastrowid

    def traces(self, limit: int = 50) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [{**dict(r), "detail": json.loads(r["detail"] or "{}")} for r in rows]

    def trace_stats(self, since_id: int = 0) -> dict:
        with self.lock:
            r = self.conn.execute(
                "SELECT COUNT(*) n, SUM(route='escalated') esc, SUM(passed) ok, SUM(cost) cost,"
                " SUM(COALESCE(teacher_cost,0)) tcost, SUM(cost IS NULL) unknown_cost FROM traces WHERE id > ?",
                (since_id,)).fetchone()
            n = r["n"] or 0
            return {"tasks": n, "escalated": r["esc"] or 0, "answered_ok": r["ok"] or 0,
                    "escalation_rate": (r["esc"] or 0) / n if n else None,
                    "credits": (r["cost"] or 0) + (r["tcost"] or 0),
                    "credits_per_1k": ((r["cost"] or 0) + (r["tcost"] or 0)) / n * 1000 if n else None,
                    "cost_known": not (r["unknown_cost"] or 0)}

    def last_trace_id(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COALESCE(MAX(id),0) FROM traces").fetchone()[0]

    # mistakes
    def add_mistake(self, **m) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO mistakes (ts, trace_id, case_id, family, question, student_model, student_sql, fix_sql,"
                " reason, verdict_source, run_id) VALUES (?,?,?,?,?,?,?,?,?,?,NULL)",
                (self.clock(), m.get("trace_id"), m.get("case_id"), m.get("family"), m["question"],
                 m["student_model"], m.get("student_sql"), m["fix_sql"], m["reason"], m["verdict_source"]))
            self.conn.commit()
            return cur.lastrowid

    def mistakes(self, unused_only: bool = False, limit: int | None = None) -> list[dict]:
        with self.lock:
            q = "SELECT * FROM mistakes" + (" WHERE run_id IS NULL" if unused_only else "") + " ORDER BY id"
            if limit:
                q += f" LIMIT {int(limit)}"
            return [dict(r) for r in self.conn.execute(q).fetchall()]

    def mark_used(self, ids: list[int], run_id: str) -> None:
        with self.lock:
            self.conn.executemany("UPDATE mistakes SET run_id = ? WHERE id = ?", [(run_id, i) for i in ids])
            self.conn.commit()

    # replay buffer of the current model's own passing queries
    def add_replay(self, **r) -> int | None:
        with self.lock:
            try:
                cur = self.conn.execute(
                    "INSERT INTO replay (ts, case_id, family, question, sql, model) VALUES (?,?,?,?,?,?)",
                    (self.clock(), r.get("case_id"), r.get("family"), r["question"], r["sql"], r.get("model")))
            except sqlite3.IntegrityError:
                return None
            self.conn.commit()
            return cur.lastrowid

    def replay(self, limit: int | None = None) -> list[dict]:
        with self.lock:
            q = "SELECT * FROM replay ORDER BY id"
            if limit:
                q += f" LIMIT {int(limit)}"
            return [dict(r) for r in self.conn.execute(q).fetchall()]

    def replay_count(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) FROM replay").fetchone()[0]

    # rejected / promoted candidates and the training set they came from
    def add_registry(self, **row) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO registry (ts, decision, candidate, incumbent, run_id, dataset_id, vintage,"
                " legacy_vintage, looks_used, alpha_used, mistake_ids, families, training_rows, report)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.clock(), row["decision"], row.get("candidate"), row.get("incumbent"),
                 row.get("run_id"), row.get("dataset_id"), row.get("vintage"), row.get("legacy_vintage"),
                 row.get("looks_used"), row.get("alpha_used"),
                 json.dumps(row.get("mistake_ids") or [], default=str),
                 json.dumps(row.get("families") or {}, default=str),
                 json.dumps(row.get("training_rows") or [], default=str),
                 json.dumps(row.get("report") or {}, default=str)))
            self.conn.commit()
            return cur.lastrowid

    def registry(self, limit: int = 50) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM registry ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                for k in ("mistake_ids", "families", "training_rows", "report"):
                    d[k] = json.loads(d[k] or ("[]" if k != "families" and k != "report" else "{}"))
                out.append(d)
            return out

    # events
    def event(self, kind: str, **detail) -> dict:
        with self.lock:
            ts = self.clock()
            self.conn.execute("INSERT INTO events (ts, kind, detail) VALUES (?,?,?)",
                              (ts, kind, json.dumps(detail, default=str)))
            self.conn.commit()
            return {"ts": ts, "kind": kind, **detail}

    def events(self, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [{"id": r["id"], "ts": r["ts"], "kind": r["kind"], **json.loads(r["detail"])} for r in rows]

    # key-value state
    def put(self, k: str, v) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v, default=str)))
            self.conn.commit()

    def get(self, k: str, default=None):
        with self.lock:
            r = self.conn.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
            return json.loads(r[0]) if r else default


def _unmark(self: Store, run_id: str) -> int:
    with self.lock:
        cur = self.conn.execute("UPDATE mistakes SET run_id = NULL WHERE run_id = ?", (run_id,))
        self.conn.commit()
        return cur.rowcount


Store.unmark = _unmark
