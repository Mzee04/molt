"""Record a run so it can be replayed in the app, and say exactly what it is.

A recording carries its provenance: whether it came from live Adaption calls
or the simulator, when, which models, and the AutoScientist run and dataset
ids, which anyone with access to that Adaption account can look up. The app
shows a recording only with that label, and refuses to call a simulated
recording a real one.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time

from . import __version__


def export(molt, path: str, note: str = "") -> dict:
    status = molt.status()
    events = list(reversed(molt.store.events(10_000)))
    traces = list(reversed(molt.store.traces(2_000)))
    runs = [e for e in events if e["kind"] == "training_started"]
    body = {
        "provenance": {
            "mode": molt.mode,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "molt_version": __version__,
            "python": platform.python_version(),
            "student": molt.base_student.name,
            "teacher": molt.teacher.name,
            "adaption_runs": [{"run_id": r.get("run_id"), "dataset_id": r.get("dataset_id")} for r in runs],
            "note": note,
        },
        "status": status,
        "events": events,
        "traces": traces,
        "mistakes": molt.store.mistakes(),
    }
    raw = json.dumps(body, sort_keys=True, default=str)
    body["sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    with open(path, "w") as f:
        json.dump(body, f, indent=1, default=str)
    return body


def load(path: str) -> dict:
    with open(path) as f:
        body = json.load(f)
    want = body.pop("sha256", None)
    got = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    body["sha256"] = want
    body["intact"] = want == got
    mode = body.get("provenance", {}).get("mode")
    body["label"] = ("Recorded live run" if mode == "live" else "SIMULATED run (seeded stand-in models, not real results)")
    return body
