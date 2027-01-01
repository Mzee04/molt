"""Command line.

  python -m molt serve                 the web app (sim mode unless ADAPTION_API_KEY is set)
  python -m molt baseline              cheap and big model on the exam cases, before any training
  python -m molt models               AutoScientist base models your key can train
  python -m molt collect --n 300       send traffic through the cascade; a training run starts at the batch size
  python -m molt status                check the AutoScientist run (run it again later; runs take a while)
  python -m molt download --out ckpt.tgz   fetch the trained checkpoint when the run has one
  python -m molt attach --base-url URL --model NAME   gate the trained model served at URL
  python -m molt export --out runs/real.json          save a recording the app can replay
  python -m molt sim-demo --out runs/sim-demo.json    a labelled simulated recording
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import diagnose, factory, gate, perturb, recording, traffic


def _print(d):
    print(json.dumps(d, indent=1, default=str))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="molt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    s.add_argument("--host", default="0.0.0.0")
    sub.add_parser("baseline")
    sub.add_parser("models")
    c = sub.add_parser("collect"); c.add_argument("--n", type=int, default=300); c.add_argument("--seed", type=int, default=7)
    sub.add_parser("status")
    d = sub.add_parser("download"); d.add_argument("--out", default="runs/best-checkpoint.tgz")
    a = sub.add_parser("attach"); a.add_argument("--base-url", required=True); a.add_argument("--model", required=True)
    a.add_argument("--price-in", type=float); a.add_argument("--price-out", type=float)
    e = sub.add_parser("export"); e.add_argument("--out", required=True); e.add_argument("--note", default="")
    sd = sub.add_parser("sim-demo"); sd.add_argument("--out", default="runs/sim-demo.json"); sd.add_argument("--n", type=int, default=600)
    sub.add_parser("registry")
    mx = sub.add_parser("mix-preview"); mx.add_argument("--share", type=float, default=0.5)
    sub.add_parser("perturb-report")
    sub.add_parser("diagnose")
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("molt.server:app", host=args.host, port=args.port)
        return 0

    if args.cmd == "sim-demo":
        m = factory.build("sim", db_path=":memory:")
        for case in traffic.stream(m.split, args.n):
            m.handle(case.question)
            if m.job:
                m.tick()
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        recording.export(m, args.out, note="Simulated with seeded stand-in models. Not real results.")
        print(f"wrote {args.out} (simulated)")
        return 0

    db = os.environ.get("MOLT_DB", "molt.db")
    m = factory.build(db_path=db)
    print(f"mode: {m.mode}  student: {m.incumbent.name}  teacher: {m.teacher.name}  db: {db}", file=sys.stderr)

    if args.cmd == "baseline":
        out = {}
        for label, model in (("cheap", m.base_student), ("big", m.teacher)):
            ph, _, _ = gate.score(m.conn, model, m.split.heldout, m.gold)
            pu, _, _ = gate.score(m.conn, model, m.split.unseen, m.gold)
            out[label] = {"model": model.name, "heldout": sum(ph) / len(ph), "heldout_n": len(ph),
                          "unseen": sum(pu) / len(pu), "unseen_n": len(pu)}
        m.store.event("baseline", **out)
        _print(out)
        return 0

    if args.cmd == "models":
        if m.mode != "live":
            print("needs ADAPTION_API_KEY", file=sys.stderr)
            return 1
        for x in m.trainer.client.autoscientist.list_models().models:
            print(getattr(x, "id", x))
        return 0

    if args.cmd == "collect":
        for i, case in enumerate(traffic.stream(m.split, args.n, args.seed), 1):
            r = m.handle(case.question)
            if i % 20 == 0:
                st = m.status()
                print(f"{i} tasks, escalation {st['stats']['escalation_rate']:.1%}, mistakes waiting {st['mistakes_waiting']}",
                      file=sys.stderr)
            if r["training_started"]:
                print(f"training started after {i} tasks: {m.job.run_id}", file=sys.stderr)
                break
        _print(m.status())
        return 0

    if args.cmd == "status":
        m.tick()
        _print({k: m.status()[k] for k in ("job", "awaiting_candidate", "incumbent", "mistakes_waiting")})
        return 0

    if args.cmd == "download":
        job = m.job or m.awaiting_candidate
        if job is None:
            print("no run to download", file=sys.stderr)
            return 1
        if not hasattr(m.trainer, "download"):
            print("download needs live mode: the simulated trainer has no checkpoint", file=sys.stderr)
            return 1
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        try:
            print(m.trainer.download(job, args.out))
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            return 1
        return 0

    if args.cmd == "attach":
        from .models import OpenAICompatModel
        price = (args.price_in, args.price_out) if args.price_in is not None and args.price_out is not None else None
        cand = OpenAICompatModel(args.base_url, args.model, os.environ.get("MOLT_CANDIDATE_API_KEY"), price)
        _print(m.attach_candidate(cand))
        _print(m.status()["last_report"])
        return 0

    if args.cmd == "export":
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        b = recording.export(m, args.out, note=args.note)
        print(f"wrote {args.out} ({b['provenance']['mode']}), sha256 {b['sha256'][:12]}")
        return 0

    if args.cmd == "registry":
        _print(m.store.registry())
        return 0

    if args.cmd == "mix-preview":
        _print(m.training_mix(args.share))
        return 0

    if args.cmd == "perturb-report":
        unused = m.store.mistakes()
        kept, dropped = perturb.filter_mistakes(m.conn, unused, m.by_id)
        _print({"checked": len(unused), "survived": len(kept), "dropped": len(dropped),
                "dropped_ids": [d["id"] for d in dropped],
                "reasons": {d["id"]: d.get("perturb", {}).get("reason") for d in dropped}})
        return 0

    if args.cmd == "diagnose":
        report = m.last_report.to_dict() if m.last_report else m.store.get("last_report")
        if not report:
            print("no gate report to diagnose", file=sys.stderr)
            return 1
        per_case = report.get("per_case") or []
        per_family = report.get("per_family") or []
        if report.get("diagnostics"):
            _print(report["diagnostics"])
            return 0
        # Older recordings stored pass/fail only. Reconstruct what we can.
        class _U:
            def __init__(self, d):
                self.n = d["n"]; self.gain = d.get("gain", d["candidate_rate"] - d["incumbent_rate"])
                self.incumbent_pass = d["incumbent_pass"]; self.candidate_pass = d["candidate_pass"]
                self.incumbent_rate = d["incumbent_rate"]; self.candidate_rate = d["candidate_rate"]
        diag = diagnose.diagnose_report(per_case, per_family, _U(report["unseen"]))
        if not any(r.get("candidate_reason") for r in per_case):
            diag["note"] = ("this report stored pass/fail only, so failure reasons and "
                            "same-wrong-answer fingerprints are incomplete")
        _print(diag)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
