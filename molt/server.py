"""Web app: the judge's view of the loop, a "try to break it" box, the gate
report, the timeline, and replays of recorded runs.

Live mode spends the deployer's Adaption credits, so typed questions are rate
limited per visitor and capped per hour.
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import factory, recording, traffic, workload
from .models import SimUnsupported

HERE = Path(__file__).parent
RUNS = Path(os.environ.get("MOLT_RUNS", HERE.parent / "runs"))
PER_IP_PER_MIN = int(os.environ.get("MOLT_PER_IP_PER_MIN", "6"))
PER_HOUR = int(os.environ.get("MOLT_TYPED_PER_HOUR", "60"))
TICK_S = float(os.environ.get("MOLT_TICK_S", "30"))
TRUST_PROXY = os.environ.get("MOLT_TRUST_PROXY", "1") != "0"


@asynccontextmanager
async def _lifespan(_app):
    molt()
    threading.Thread(target=_ticker, daemon=True).start()
    yield


app = FastAPI(title="Molt", version="0.1.0", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

_state = {"molt": None}
_lock = threading.RLock()
_limit_lock = threading.Lock()
_hits: dict[str, deque] = defaultdict(deque)
_hour: deque = deque()


def molt():
    with _lock:
        if _state["molt"] is None:
            m = factory.build(db_path=os.environ.get("MOLT_DB", ":memory:"))
            if m.mode == "live":
                m.config.async_train = True
            _state["molt"] = m
        return _state["molt"]


def _ticker():
    while True:
        m = _state["molt"]
        try:
            if m is not None and m.job is not None:
                m.tick()
        except Exception as e:  # noqa: BLE001
            if m is not None:
                m.store.event("tick_error", error=str(e)[:300])
        time.sleep(2 if (m is not None and m.mode == "sim") else TICK_S)


def _client_ip(request: Request) -> str:
    if TRUST_PROXY:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            first = xff.split(",")[0].strip()
            if first:
                return first
        xri = request.headers.get("x-real-ip", "").strip()
        if xri:
            return xri
    return request.client.host if request.client else "?"


def _limit(ip: str):
    with _limit_lock:
        now = time.time()
        q = _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        while _hour and now - _hour[0] > 3600:
            _hour.popleft()
        if len(q) >= PER_IP_PER_MIN:
            raise HTTPException(429, "Slow down: a few questions a minute per visitor.")
        if len(_hour) >= PER_HOUR:
            raise HTTPException(429, "This demo's hourly question budget is used up. Try again later.")
        q.append(now)
        _hour.append(now)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=400)


class SimRun(BaseModel):
    n: int = Field(default=100, ge=1, le=400)


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True, "mode": molt().mode}


@app.get("/api/status")
def status():
    m = molt()
    st = m.status()
    recent = m.store.traces(100)
    st["recent"] = {"n": len(recent),
                    "escalation_rate": (sum(t["route"] == "escalated" for t in recent) / len(recent)) if recent else None}
    return st


@app.get("/api/events")
def events(limit: int = 60):
    return molt().store.events(min(limit, 500))


@app.get("/api/registry")
def registry(limit: int = 50):
    return molt().store.registry(min(limit, 200))


@app.get("/api/replay")
def replay(limit: int = 50):
    rows = molt().store.replay()
    return {"n": len(rows), "rows": rows[: min(limit, 200)]}


@app.get("/api/mix-preview")
def mix_preview(share: float = 0.5):
    return molt().training_mix(share)


@app.get("/api/traces")
def traces(limit: int = 30):
    out = []
    for t in molt().store.traces(min(limit, 200)):
        d = t["detail"]
        out.append({k: t[k] for k in ("id", "ts", "question", "route", "model", "passed", "reason", "verdict_source",
                                       "cost", "teacher_cost", "family", "mode")} | {"student_sql": d.get("student", {}).get("sql")})
    return out


@app.get("/api/questions")
def questions(n: int = 8, seed: int | None = None):
    m = molt()
    rng = random.Random(seed)
    train = rng.sample(m.split.train, min(n, len(m.split.train)))
    exam = rng.sample(m.split.heldout, 2) + rng.sample(m.split.unseen, 1)
    return {"traffic": [{"question": c.question, "family": c.family} for c in train],
            "exam": [{"question": c.question, "family": c.family,
                      "why": "never-trained family" if c.family in workload.UNSEEN_FAMILIES else "held-out case"} for c in exam],
            "vintage": m.vintage,
            "free_text": m.mode == "live"}


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    m = molt()
    _limit(_client_ip(request))
    try:
        return m.handle(body.question)
    except SimUnsupported as e:
        raise HTTPException(400, str(e))


@app.post("/api/sim/run")
def sim_run(body: SimRun):
    m = molt()
    if m.mode != "sim":
        raise HTTPException(400, "Bulk traffic runs only in simulated mode; live traffic is run from the command line.")
    for case in traffic.stream(m.split, body.n, seed=int(time.time()) % 10_000):
        m.handle(case.question)
        if m.job:
            m.tick()
    return m.status()


@app.post("/api/sim/reset")
def sim_reset():
    if molt().mode != "sim":
        raise HTTPException(400, "Reset is only for simulated mode.")
    with _lock:
        _state["molt"] = factory.build("sim", db_path=":memory:")
    return {"ok": True}


@app.get("/api/recordings")
def recordings():
    out = []
    for p in sorted(RUNS.glob("*.json")):
        try:
            b = recording.load(str(p))
        except Exception:  # noqa: BLE001
            continue
        out.append({"name": p.stem, "label": b["label"], "mode": b["provenance"].get("mode"),
                    "recorded_at": b["provenance"].get("recorded_at"), "intact": b["intact"],
                    "adaption_runs": b["provenance"].get("adaption_runs", [])})
    return out


@app.get("/api/recordings/{name}")
def recording_body(name: str):
    if not name.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(400, "bad name")
    p = RUNS / f"{name}.json"
    if not p.exists():
        raise HTTPException(404, "no such recording")
    b = recording.load(str(p))
    b["traces"] = b["traces"][-200:]
    return JSONResponse(b)
