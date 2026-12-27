"""Runs the page script against real API responses in Node with a stub DOM,
so a broken render shows up in the test run, not in front of a judge."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_script_renders_real_responses(monkeypatch, tmp_path):
    monkeypatch.setenv("MOLT_MODE", "sim")
    monkeypatch.setenv("MOLT_DB", ":memory:")
    monkeypatch.setenv("MOLT_RUNS", str(tmp_path))
    import importlib

    from molt import factory, recording, server
    importlib.reload(server)
    recording.export(factory.build("sim", db_path=":memory:"), str(tmp_path / "demo.json"))
    with TestClient(server.app) as c:
        c.post("/api/sim/run", json={"n": 200})
        q = c.get("/api/questions?n=12&seed=2").json()
        fx = {"/api/status": c.get("/api/status").json(),
              "/api/events?limit=60": c.get("/api/events?limit=60").json(),
              "/api/traces?limit=30": c.get("/api/traces?limit=30").json(),
              "/api/questions?n=12": q, "/api/recordings": c.get("/api/recordings").json(),
              "/api/ask": c.post("/api/ask", json={"question": q["traffic"][0]["question"]}).json(),
              "/api/recordings/demo": c.get("/api/recordings/demo").json()}
    f = tmp_path / "fx.json"
    f.write_text(json.dumps(fx))
    out = subprocess.run(["node", str(ROOT / "tests/js/smoke.mjs"), str(ROOT / "molt/static/app.js"), str(f)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Simulated mode" in out.stdout
