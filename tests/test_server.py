import importlib
import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MOLT_MODE", "sim")
    monkeypatch.setenv("MOLT_DB", ":memory:")
    monkeypatch.setenv("MOLT_RUNS", str(tmp_path))
    monkeypatch.setenv("MOLT_PER_IP_PER_MIN", "3")
    from molt import server
    importlib.reload(server)
    with TestClient(server.app) as c:
        c.tmp = tmp_path
        yield c


def test_pages_and_status(client):
    assert client.get("/").status_code == 200 and "Try to break it" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/healthz").json() == {"ok": True, "mode": "sim"}
    s = client.get("/api/status").json()
    assert s["mode"] == "sim" and s["incumbent"] == "sim/cheap-model"


def test_ask_and_rate_limit(client):
    q = client.get("/api/questions?n=3&seed=1").json()
    assert not q["free_text"] and len(q["exam"]) == 3
    r = client.post("/api/ask", json={"question": q["traffic"][0]["question"]})
    assert r.status_code == 200 and r.json()["student"]["verdict"]["source"] == "gold"
    assert client.post("/api/ask", json={"question": "how many shops exist"}).status_code == 400
    client.post("/api/ask", json={"question": q["traffic"][1]["question"]})
    assert client.post("/api/ask", json={"question": q["traffic"][2]["question"]}).status_code == 429


def test_sim_run_and_reset(client):
    s = client.post("/api/sim/run", json={"n": 300}).json()  # the run seed comes from the clock; 300 tasks always reach the training batch
    assert s["stats"]["tasks"] == 300
    assert any(e["kind"] == "training_started" for e in client.get("/api/events").json())
    assert client.post("/api/sim/reset").json() == {"ok": True}
    assert client.get("/api/status").json()["stats"]["tasks"] == 0


def test_recordings(client):
    from molt import factory, recording
    m = factory.build("sim", db_path=":memory:")
    recording.export(m, str(client.tmp / "demo.json"), note="test")
    lst = client.get("/api/recordings").json()
    assert lst[0]["name"] == "demo" and lst[0]["mode"] == "sim" and lst[0]["intact"]
    body = client.get("/api/recordings/demo").json()
    assert body["label"].startswith("SIMULATED")
    assert client.get("/api/recordings/..%2Fetc").status_code in (400, 404)
    assert client.get("/api/recordings/nope").status_code == 404


def test_tampered_recording_is_flagged(tmp_path):
    from molt import factory, recording
    m = factory.build("sim", db_path=":memory:")
    p = tmp_path / "r.json"
    recording.export(m, str(p))
    b = json.loads(p.read_text())
    b["provenance"]["mode"] = "live"
    p.write_text(json.dumps(b))
    got = recording.load(str(p))
    assert not got["intact"]


def test_proxy_aware_rate_limit_respects_x_forwarded_for(client):
    q = client.get("/api/questions?n=4&seed=1").json()["traffic"]
    h1 = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
    h2 = {"X-Forwarded-For": "203.0.113.20, 10.0.0.1"}
    for i in range(3):
        assert client.post("/api/ask", json={"question": q[i]["question"]}, headers=h1).status_code == 200
    assert client.post("/api/ask", json={"question": q[0]["question"]}, headers=h1).status_code == 429
    # A second visitor behind the same proxy gets their own bucket
    assert client.post("/api/ask", json={"question": q[0]["question"]}, headers=h2).status_code == 200


def test_proxy_rate_limit_can_be_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("MOLT_MODE", "sim")
    monkeypatch.setenv("MOLT_DB", ":memory:")
    monkeypatch.setenv("MOLT_RUNS", str(tmp_path))
    monkeypatch.setenv("MOLT_PER_IP_PER_MIN", "2")
    monkeypatch.setenv("MOLT_TRUST_PROXY", "0")
    from molt import server
    importlib.reload(server)
    with TestClient(server.app) as c:
        q = c.get("/api/questions?n=3&seed=1").json()["traffic"]
        assert c.post("/api/ask", json={"question": q[0]["question"]}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
        assert c.post("/api/ask", json={"question": q[1]["question"]}, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200
        assert c.post("/api/ask", json={"question": q[2]["question"]}, headers={"X-Forwarded-For": "3.3.3.3"}).status_code == 429
