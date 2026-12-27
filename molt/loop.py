"""The Molt loop.

serve -> check -> keep mistakes -> train -> gate -> switch -> watch -> roll back

Every request goes to the current cheap model first. A verifier checks the
answer. If it fails, the big model answers instead, and if the big model's
answer passes, the pair (question, fix) is kept as a mistake. Once enough
mistakes are kept, they go to AutoScientist as a training batch. When the run
finishes, the trained model faces the gate. If it passes, it takes over, and a
sequential test watches its live failure rate and rolls it back if that climbs.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from . import agent, dataset, gate, verifier, workload
from .models import SimUnsupported
from .stats import SPRT
from .trainer import Job


@dataclass
class LoopConfig:
    batch_threshold: int = 40          # mistakes needed before a training run starts
    rollback_slack: float = 0.10       # SPRT H1 = worst failure rate the gate allows + this
    rollback_alpha: float = 0.02
    rollback_beta: float = 0.10
    shadow_typed: bool = True          # typed questions also go to the big model, to check the answer
    train_on_unverified: bool = False  # train on mistakes checked only against the big model (typed questions)


class Molt:
    def __init__(self, conn, store, student, teacher, trainer, candidate_factory=None,
                 cases=None, config: LoopConfig | None = None, rules: gate.GateRules | None = None):
        self.conn = conn
        self.store = store
        self.incumbent = student
        self.base_student = student
        self.previous = None
        self.teacher = teacher
        self.trainer = trainer
        self.candidate_factory = candidate_factory
        self.config = config or LoopConfig()
        self.rules = rules or gate.GateRules()
        self.cases = cases if cases is not None else workload.generate(conn)
        self.split = workload.split(self.cases)
        self.by_question = {c.question: c for c in self.cases}
        self._heldout_ids = {c.id for c in self.split.heldout}
        self.gold = {c.id: verifier.run(conn, c.gold_sql)[0] for c in self.cases}
        self.job: Job | None = None
        self.monitor: SPRT | None = None
        self.last_report: gate.GateReport | None = None
        self.awaiting_candidate: Job | None = None
        self._teacher_costs: list[float] = []
        self.lock = threading.RLock()
        self.generation = 0
        self.failed_in_row = int(self.store.get("failed_in_row", 0) or 0)
        saved = self.store.get("job")
        if saved:
            self.job = Job(**saved)
        waiting = self.store.get("awaiting")
        if waiting:
            self.awaiting_candidate = Job(**waiting)
        self.store.event("started", student=student.name, teacher=teacher.name, mode=self.mode,
                         heldout=len(self.split.heldout), unseen=len(self.split.unseen))

    @property
    def mode(self) -> str:
        modes = {self.incumbent.mode, self.teacher.mode, getattr(self.trainer, "mode", "live")}
        return "sim" if "sim" in modes else "live"

    @property
    def teacher_cost_avg(self) -> float | None:
        return sum(self._teacher_costs) / len(self._teacher_costs) if self._teacher_costs else None

    # ------------------------------------------------------------- serving

    def handle(self, question: str) -> dict:
        """Answer one question through the cascade. Returns what happened."""
        with self.lock:
            case = self.by_question.get(question.strip())
            gold = self.gold[case.id] if case else None
            ordered = case.ordered if case else False
            is_exam = case is not None and (case.family in workload.UNSEEN_FAMILIES or case.id in self._heldout_ids)

            s = agent.attempt(self.incumbent, question)
            t = None
            ref_rows = None
            if case is None and self.config.shadow_typed:
                t = agent.attempt(self.teacher, question)
                tv0 = agent.check(self.conn, t)
                ref_rows = tv0.rows if tv0.passed else None
            sv = agent.check(self.conn, s, gold_rows=gold, ordered=ordered, reference_rows=ref_rows)

            route, answer, tv = "student", s, None
            mistake_id = None
            if not sv.passed:
                route = "escalated"
                t = t or agent.attempt(self.teacher, question)
                tv = agent.check(self.conn, t, gold_rows=gold, ordered=ordered)
                answer = t
                if tv.passed and not is_exam:
                    mistake_id = -1   # filled after the trace exists
            if t is not None and t.cost is not None:
                self._teacher_costs.append(t.cost)

            final = tv if tv is not None else sv
            trace_id = self.store.add_trace(
                case_id=case.id if case else None, family=case.family if case else None, question=question,
                route=route, model=answer.model, passed=final.passed, reason=final.reason,
                verdict_source=sv.source, cost=s.cost, teacher_cost=(t.cost if route == "escalated" and t else None),
                mode=self.mode, detail={"student": s.to_dict(), "student_verdict": sv.to_dict(),
                                        "teacher": t.to_dict() if t else None,
                                        "teacher_verdict": tv.to_dict() if tv else None})
            if mistake_id == -1:
                mistake_id = self.store.add_mistake(
                    trace_id=trace_id, case_id=case.id if case else None, family=case.family if case else None,
                    question=question, student_model=s.model, student_sql=s.sql, fix_sql=t.sql,
                    reason=sv.reason, verdict_source=sv.source)

            rolled = self._watch(sv.passed)
            started = self.maybe_train()
            trainable = mistake_id is not None and (sv.source == verifier.GOLD or self.config.train_on_unverified)
            return {"question": question, "route": route, "passed": final.passed, "trace_id": trace_id,
                    "mistake_id": mistake_id, "trainable": trainable, "case": case.id if case else None,
                    "family": case.family if case else None, "exam_case": is_exam,
                    "student": {**s.to_dict(), "verdict": sv.to_dict()},
                    "teacher": ({**t.to_dict(), "verdict": (tv or agent.check(self.conn, t, gold_rows=gold, ordered=ordered)).to_dict()}
                                if t else None),
                    "rolled_back": rolled, "training_started": started, "mode": self.mode}

    def _watch(self, passed: bool) -> bool:
        if self.monitor is None or self.previous is None:
            return False
        state = self.monitor.update(not passed)
        if state == "rollback":
            bad = self.incumbent.name
            self.incumbent, self.previous = self.previous, None
            self.store.put("incumbent_spec", getattr(self.incumbent, "spec", None))
            self.store.event("rolled_back", model=bad, back_to=self.incumbent.name, monitor=self.monitor.to_dict())
            self.monitor = None
            return True
        return False

    # ------------------------------------------------------------ training

    def eligible_mistakes(self) -> list[dict]:
        """Unused mistakes that may be trained on. By default only those checked against a gold
        answer: a typed question checked against the big model could teach the wrong thing, and
        anyone can type into a public demo."""
        unused = self.store.mistakes(unused_only=True)
        if self.config.train_on_unverified:
            return unused
        return [m for m in unused if m["verdict_source"] == verifier.GOLD]

    def maybe_train(self) -> bool:
        if self.job is not None or self.awaiting_candidate is not None:
            return False
        unused = self.eligible_mistakes()
        # after a failed run, wait for more mistakes before spending credits on another
        if len(unused) < self.config.batch_threshold * (1 + self.failed_in_row):
            return False
        batch = dataset.build(unused, self.split.heldout + self.split.unseen)
        if not batch.rows:
            return False
        try:
            job = self.trainer.submit(batch)
        except Exception as e:  # noqa: BLE001 - surface any provider error in the timeline
            self.store.event("training_failed_to_start", error=str(e)[:300])
            return False
        self.job = job
        self._save()
        self.store.mark_used(batch.mistake_ids, job.run_id)
        self.store.event("training_started", run_id=job.run_id, dataset_id=job.dataset_id, mode=job.mode,
                         rows=job.rows, effective_rows=job.effective_rows, families=batch.families,
                         dropped_exact=batch.dropped_exact, dropped_near=batch.dropped_near,
                         augmentation_domain_rows=batch.augmentation_domain_rows,
                         augmentation_general_rows=batch.augmentation_general_rows)
        return True

    def tick(self) -> dict | None:
        """Check on a running training job; gate the result when it lands."""
        with self.lock:
            if self.job is None:
                return None
            before = self.job.status
            job = self.trainer.poll(self.job)
            if job.status != before:
                self.store.event("training_status", run_id=job.run_id, status=job.status,
                                 iterations_completed=job.iterations_completed, best_win_rate=job.best_win_rate)
            if not job.done:
                self._save()
                return {"status": job.status}
            self.job = None
            self._save()
            if job.status != "succeeded":
                self.failed_in_row += 1
                self.store.put("failed_in_row", self.failed_in_row)
                n = self.store.unmark(job.run_id)
                self.store.event("training_ended", run_id=job.run_id, status=job.status, error=job.error,
                                 mistakes_returned=n)
                return {"status": job.status}
            self.failed_in_row = 0
            self.store.put("failed_in_row", 0)
            cand = self.candidate_factory(job, self.incumbent) if self.candidate_factory else None
            if cand is None:
                self.awaiting_candidate = job
                self._save()
                self.store.event("awaiting_endpoint", run_id=job.run_id, best_win_rate=job.best_win_rate,
                                 note="AutoScientist finished. Serve the checkpoint on an OpenAI-compatible "
                                      "endpoint and attach it, then the gate runs.")
                return {"status": "awaiting_endpoint"}
            return self.gate_candidate(cand, job)

    def attach_candidate(self, cand) -> dict:
        """Hand Molt the endpoint serving a finished run's checkpoint; the gate runs at once."""
        if self.awaiting_candidate is None:
            raise RuntimeError("no finished training run is waiting for an endpoint")
        return self.gate_candidate(cand, self.awaiting_candidate)

    def gate_candidate(self, cand, job: Job | None = None) -> dict:
        with self.lock:
            self.awaiting_candidate = None
            self._save()
            rep = gate.run_gate(self.conn, self.incumbent, cand, self.split.heldout, self.split.unseen,
                                self.gold, self.teacher_cost_avg, self.rules)
            self.last_report = rep
            self.store.put("last_report", rep.to_dict())
            self.store.event("gated", run_id=job.run_id if job else None, candidate=cand.name,
                             incumbent=self.incumbent.name, decision=rep.decision, reasons=rep.reasons,
                             heldout_incumbent=rep.heldout.incumbent_rate, heldout_candidate=rep.heldout.candidate_rate,
                             p_value=rep.heldout.p_value, b=rep.heldout.b, c=rep.heldout.c,
                             unseen_incumbent=rep.unseen.incumbent_rate, unseen_candidate=rep.unseen.candidate_rate,
                             cost_incumbent=rep.incumbent_cost_per_task, cost_candidate=rep.candidate_cost_per_task)
            if rep.decision == "promote":
                self.previous, self.incumbent = self.incumbent, cand
                self.generation += 1
                # H0 is the worst failure rate the gate's 95% interval allows, so a model is not
                # rolled back just because the held-out sample flattered it.
                p0 = min(0.9, max(0.02, 1 - rep.heldout.candidate_ci[0]))
                p1 = min(0.97, p0 + self.config.rollback_slack)
                self.monitor = SPRT(p0, p1, self.config.rollback_alpha, self.config.rollback_beta)
                self.store.put("incumbent_spec", getattr(cand, "spec", None))
                self.store.event("promoted", model=cand.name, replaced=self.previous.name, monitor=self.monitor.to_dict())
            else:
                self.store.event("rejected", model=cand.name, kept=self.incumbent.name)
            return {"status": "gated", "decision": rep.decision}

    def _save(self) -> None:
        self.store.put("job", self.job.to_dict() if self.job else None)
        self.store.put("awaiting", self.awaiting_candidate.to_dict() if self.awaiting_candidate else None)

    # -------------------------------------------------------------- status

    def status(self) -> dict:
        unused = len(self.eligible_mistakes())
        held = len(self.store.mistakes(unused_only=True)) - unused
        return {"mode": self.mode, "mistakes_held_for_review": held, "incumbent": self.incumbent.name, "teacher": self.teacher.name,
                "previous": self.previous.name if self.previous else None, "generation": self.generation,
                "stats": self.store.trace_stats(), "mistakes_waiting": unused,
                "batch_threshold": self.config.batch_threshold,
                "job": self.job.to_dict() if self.job else None,
                "awaiting_candidate": self.awaiting_candidate.to_dict() if self.awaiting_candidate else None,
                "monitor": self.monitor.to_dict() if self.monitor else None,
                "last_report": self.last_report.to_dict() if self.last_report else self.store.get("last_report"),
                "heldout_cases": len(self.split.heldout), "unseen_cases": len(self.split.unseen),
                "train_cases": len(self.split.train), "time": time.time()}
