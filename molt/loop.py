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

from . import agent, dataset, gate, perturb, verifier, workload
from .models import SimUnsupported
from provegate.stats import SPRT
from .trainer import Job


@dataclass
class LoopConfig:
    batch_threshold: int = 40          # mistakes needed before a training run starts
    rollback_slack: float = 0.10       # SPRT H1 = worst failure rate the gate allows + this
    rollback_alpha: float = 0.02
    rollback_beta: float = 0.10
    shadow_typed: bool = True          # typed questions also go to the big model, to check the answer
    train_on_unverified: bool = False  # train on mistakes checked only against the big model (typed questions)
    start_backoff_s: float = 60.0      # base cooldown after a failed training start (doubles per failure)
    async_train: bool = False          # run trainer.submit in a background worker so web requests don't block
    perturb_pairs: bool = True         # keep a fix only if it survives a one-row database change
    mix_replay: bool = False           # mix passing queries into the next batch; off until a run asks for it
    replay_share: float = 0.5          # target share of passing queries when mix_replay is on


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
        self.by_question = {c.question: c for c in self.cases}
        self.by_id = {c.id: c for c in self.cases}
        self.gate_looks = int(self.store.get("gate_looks", 0) or 0)
        self.vintage = self.gate_looks  # first look uses vintage 0; each later look draws a fresh set
        self._apply_vintage()
        self.gold = {c.id: verifier.run(conn, c.gold_sql)[0] for c in self.cases}
        self.job: Job | None = None
        self.monitor: SPRT | None = None
        self.last_report: gate.GateReport | None = None
        self.awaiting_candidate: Job | None = None
        self._teacher_costs: list[float] = []
        self.lock = threading.RLock()
        self._starting = False
        self._start_thread: threading.Thread | None = None
        self.failed_in_row = int(self.store.get("failed_in_row", 0) or 0)
        self._next_train_attempt_at = float(self.store.get("next_train_attempt_at", 0.0) or 0.0)
        self.generation = 0
        saved_gen = int(self.store.get("generation", 0) or 0)
        spec = self.store.get("incumbent_spec")
        if spec and spec.get("kind") == "openai":
            self.generation = saved_gen
        self._restore_monitor()
        saved = self.store.get("job")
        if saved:
            self.job = Job(**saved)
        waiting = self.store.get("awaiting")
        if waiting:
            self.awaiting_candidate = Job(**waiting)
        self.store.event("started", student=student.name, teacher=teacher.name, mode=self.mode,
                         heldout=len(self.split.heldout), unseen=len(self.split.unseen))

    def _apply_vintage(self) -> None:
        """Serve traffic that is not on vintage 0 or the current held-out vintage."""
        self.split = workload.serving_split(self.cases, self.vintage)
        vintages = workload.used_vintages(self.vintage)
        exam = workload.exam_cases(self.cases, vintages)
        self._exam_ids = {c.id for c in exam}
        self._heldout_ids = {c.id for c in self.split.heldout}
        self.legacy_heldout = workload.split(self.cases, 0).heldout

    def _exam_for_training(self):
        return workload.exam_cases(self.cases, workload.used_vintages(self.vintage))

    def _build_batch(self, mistakes: list[dict]) -> dataset.Batch:
        replay = self.store.replay() if self.config.mix_replay else None
        share = self.config.replay_share if self.config.mix_replay else 0.0
        return dataset.build(mistakes, self._exam_for_training(), conn=self.conn if self.config.perturb_pairs else None,
                             cases_by_id=self.by_id, replay=replay, pass_share=share)

    def training_mix(self, pass_share: float | None = None) -> dict:
        """Preview a ~50/50 mix of replayed passes and kept fixes. Does not start a run."""
        share = self.config.replay_share if pass_share is None else pass_share
        unused = self.eligible_mistakes()
        batch = dataset.build(unused, self._exam_for_training(),
                              conn=self.conn if self.config.perturb_pairs else None,
                              cases_by_id=self.by_id, replay=self.store.replay(), pass_share=share)
        return {"pass_share": share, "fix_rows": batch.fix_rows, "replay_rows": batch.replay_rows,
                "rows": len(batch.rows), "families": batch.families,
                "dropped_exact": batch.dropped_exact, "dropped_near": batch.dropped_near,
                "dropped_perturb": batch.dropped_perturb, "replay_available": self.store.replay_count(),
                "mistakes_waiting": len(unused)}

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
            is_exam = case is not None and case.id in self._exam_ids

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
                    keep = True
                    if self.config.perturb_pairs and case is not None:
                        chk = perturb.survives(self.conn, case.gold_sql, t.sql, ordered=case.ordered,
                                               seed=case.bucket)
                        if not chk["kept"]:
                            keep = False
                            self.store.event("pair_dropped_perturbation", case_id=case.id, family=case.family,
                                             reason=chk.get("reason"), mutation=chk.get("mutation"))
                    if keep:
                        mistake_id = -1   # filled after the trace exists
            elif sv.passed and case is not None and not is_exam and s.sql:
                self.store.add_replay(case_id=case.id, family=case.family, question=question,
                                      sql=s.sql, model=s.model)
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
        self._save_monitor()
        if state == "rollback":
            bad = self.incumbent.name
            self.incumbent, self.previous = self.previous, None
            self.store.put("incumbent_spec", getattr(self.incumbent, "spec", None))
            self.store.event("rolled_back", model=bad, back_to=self.incumbent.name, monitor=self.monitor.to_dict())
            self.monitor = None
            self._save_monitor()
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

    def _record_start_failure(self, err: Exception) -> None:
        self.failed_in_row += 1
        self.store.put("failed_in_row", self.failed_in_row)
        backoff = min(3600.0, self.config.start_backoff_s * (2 ** (self.failed_in_row - 1)))
        self._next_train_attempt_at = time.time() + backoff
        self.store.put("next_train_attempt_at", self._next_train_attempt_at)
        self.store.event("training_failed_to_start", error=str(err)[:300],
                         failed_in_row=self.failed_in_row, retry_after_s=round(backoff, 1))

    def _commit_started_job(self, job: Job, batch: dataset.Batch) -> None:
        self.job = job
        self._next_train_attempt_at = 0.0
        self.store.put("next_train_attempt_at", None)
        self._save()
        self.store.mark_used(batch.mistake_ids, job.run_id)
        self.store.event("training_started", run_id=job.run_id, dataset_id=job.dataset_id, mode=job.mode,
                         rows=job.rows, effective_rows=job.effective_rows, families=batch.families,
                         dropped_exact=batch.dropped_exact, dropped_near=batch.dropped_near,
                         dropped_perturb=batch.dropped_perturb, replay_rows=batch.replay_rows,
                         fix_rows=batch.fix_rows,
                         augmentation_domain_rows=batch.augmentation_domain_rows,
                         augmentation_general_rows=batch.augmentation_general_rows)

    def _submit_worker(self, batch: dataset.Batch) -> None:
        try:
            job = self.trainer.submit(batch)
        except Exception as e:  # noqa: BLE001 - surface any provider error in the timeline
            with self.lock:
                self._starting = False
                self._record_start_failure(e)
            return
        with self.lock:
            self._starting = False
            self._commit_started_job(job, batch)

    def maybe_train(self) -> bool:
        with self.lock:
            if self.job is not None or self.awaiting_candidate is not None or self._starting:
                return False
            if self._next_train_attempt_at and time.time() < self._next_train_attempt_at:
                return False
            unused = self.eligible_mistakes()
            # after a failed run or failed start, wait for more mistakes before spending credits on another
            if len(unused) < self.config.batch_threshold * (1 + self.failed_in_row):
                return False
            batch = self._build_batch(unused)
            if not batch.rows:
                return False
            if self.config.async_train:
                self._starting = True
                self.store.event("training_submitting", rows=len(batch.rows),
                                 effective_rows=batch.effective_rows, families=batch.families)
                t = threading.Thread(target=self._submit_worker, args=(batch,), daemon=True)
                self._start_thread = t
                t.start()
                return True
            try:
                job = self.trainer.submit(batch)
            except Exception as e:  # noqa: BLE001 - surface any provider error in the timeline
                self._record_start_failure(e)
                return False
            self._commit_started_job(job, batch)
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
                                 iterations_completed=job.iterations_completed, best_win_rate=job.best_win_rate,
                                 model=job.model)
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
            self._next_train_attempt_at = 0.0
            self.store.put("next_train_attempt_at", None)
            cand = self.candidate_factory(job, self.incumbent) if self.candidate_factory else None
            if cand is None:
                self.awaiting_candidate = job
                self._save()
                self.store.event("awaiting_endpoint", run_id=job.run_id, best_win_rate=job.best_win_rate,
                                 model=job.model,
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
            looks_used = self.gate_looks + 1
            vintage = self.gate_looks
            fresh = workload.split(self.cases, vintage)
            legacy = workload.split(self.cases, 0).heldout
            exam = workload.exam_cases(self.cases, workload.used_vintages(vintage))
            rep = gate.run_gate(self.conn, self.incumbent, cand, fresh.heldout, fresh.unseen,
                                self.gold, self.teacher_cost_avg, self.rules,
                                legacy_heldout=legacy, vintage=vintage, looks_used=looks_used)
            self.last_report = rep
            self.store.put("last_report", rep.to_dict())
            mistake_ids = []
            families = {}
            training_rows = []
            if job is not None:
                used = [m for m in self.store.mistakes() if m.get("run_id") == job.run_id]
                mistake_ids = [m["id"] for m in used]
                for m in used:
                    families[m.get("family") or "typed"] = families.get(m.get("family") or "typed", 0) + 1
                    training_rows.append({"id": m["id"], "case_id": m.get("case_id"), "family": m.get("family"),
                                          "question": m["question"], "fix_sql": m.get("fix_sql")})
            self.store.add_registry(
                decision=rep.decision, candidate=cand.name, incumbent=self.incumbent.name,
                run_id=job.run_id if job else None, dataset_id=job.dataset_id if job else None,
                vintage=vintage, legacy_vintage=0, looks_used=looks_used, alpha_used=rep.alpha_used,
                mistake_ids=mistake_ids, families=families, training_rows=training_rows,
                report={"reasons": rep.reasons, "heldout": {"n": rep.heldout.n, "gain": rep.heldout.gain,
                                                            "p_value": rep.heldout.p_value},
                        "legacy_heldout": None if rep.legacy_heldout is None else {
                            "n": rep.legacy_heldout.n, "gain": rep.legacy_heldout.gain,
                            "p_value": rep.legacy_heldout.p_value},
                        "unseen": {"n": rep.unseen.n, "gain": rep.unseen.gain},
                        "per_family": rep.per_family, "failure_summary": rep.failure_summary,
                        "diagnostics": {"control_condition": rep.diagnostics.get("control_condition"),
                                        "collapsed_families": rep.diagnostics.get("collapsed_families")}})
            error_refusal = bool(rep.errors) and rep.errors.get("error_rate", 0) > (
                self.rules.max_error_rate if self.rules else 0.05)
            if not error_refusal:
                self.gate_looks = looks_used
                self.store.put("gate_looks", self.gate_looks)
                self.vintage = self.gate_looks
                self._apply_vintage()
            elif job is not None:
                # The exam was not usable, so keep the finished run waiting for another gate.
                self.awaiting_candidate = job
            self.store.event("gated", run_id=job.run_id if job else None, candidate=cand.name,
                             incumbent=self.incumbent.name, decision=rep.decision, reasons=rep.reasons,
                             heldout_incumbent=rep.heldout.incumbent_rate, heldout_candidate=rep.heldout.candidate_rate,
                             p_value=rep.heldout.p_value, p_display=rep.heldout.p_display,
                             b=rep.heldout.b, c=rep.heldout.c,
                             unseen_incumbent=rep.unseen.incumbent_rate, unseen_candidate=rep.unseen.candidate_rate,
                             cost_incumbent=rep.incumbent_cost_per_task, cost_candidate=rep.candidate_cost_per_task,
                             per_family=rep.per_family, vintage=vintage, looks_used=looks_used,
                             alpha_used=rep.alpha_used, failure_summary=rep.failure_summary,
                             exam_ids=[c.id for c in exam], errors=rep.errors)
            if rep.decision == "promote":
                self.previous, self.incumbent = self.incumbent, cand
                self.generation += 1
                # H0 is the worst failure rate the gate's 95% interval allows, so a model is not
                # rolled back just because the held-out sample flattered it.
                p0 = min(0.9, max(0.02, 1 - rep.heldout.candidate_ci[0]))
                p1 = min(0.97, p0 + self.config.rollback_slack)
                self.monitor = SPRT(p0, p1, self.config.rollback_alpha, self.config.rollback_beta)
                self.store.put("incumbent_spec", getattr(cand, "spec", None))
                self._save()
                self.store.event("promoted", model=cand.name, replaced=self.previous.name, monitor=self.monitor.to_dict())
            elif rep.decision == "inconclusive":
                self._save()
                self.store.event("inconclusive", model=cand.name, kept=self.incumbent.name, reasons=rep.reasons)
            else:
                self.store.event("rejected", model=cand.name, kept=self.incumbent.name)
            return {"status": "gated", "decision": rep.decision}

    def _save(self) -> None:
        self.store.put("job", self.job.to_dict() if self.job else None)
        self.store.put("awaiting", self.awaiting_candidate.to_dict() if self.awaiting_candidate else None)
        self.store.put("generation", self.generation)
        self.store.put("gate_looks", self.gate_looks)
        self._save_monitor()

    def _save_monitor(self) -> None:
        if self.monitor is None:
            self.store.put("monitor", None)
            return
        d = self.monitor.to_dict()
        d.update(alpha=self.monitor.alpha, beta=self.monitor.beta, llr=self.monitor.llr)
        self.store.put("monitor", d)

    def _restore_monitor(self) -> None:
        """A promoted model keeps being watched after a restart. Only meaningful when the
        promoted endpoint itself was restored; a simulated promotion is not persisted."""
        saved = self.store.get("monitor")
        spec = self.store.get("incumbent_spec")
        if not saved or not spec or spec.get("kind") != "openai":
            return
        current = getattr(self.incumbent, "spec", None)
        if not isinstance(current, dict) or current.get("kind") != "openai" or current.get("model") != spec.get("model"):
            return
        mon = SPRT(saved["p0"], saved["p1"], saved.get("alpha", self.config.rollback_alpha),
                   saved.get("beta", self.config.rollback_beta))
        mon.llr = float(saved.get("llr", 0.0))
        mon.n = int(saved.get("n", 0))
        mon.failures = int(saved.get("failures", 0))
        mon.accepted_rounds = int(saved.get("accepted_rounds", 0))
        if hasattr(mon, "_set_bounds"):
            mon._set_bounds()
        self.monitor = mon

    # -------------------------------------------------------------- status

    def status(self) -> dict:
        with self.lock:
            unused = len(self.eligible_mistakes())
            held = len(self.store.mistakes(unused_only=True)) - unused
            return {"mode": self.mode, "mistakes_held_for_review": held, "incumbent": self.incumbent.name,
                    "teacher": self.teacher.name,
                    "previous": self.previous.name if self.previous else None, "generation": self.generation,
                    "stats": self.store.trace_stats(), "mistakes_waiting": unused,
                    "batch_threshold": self.config.batch_threshold,
                    "training_starting": self._starting,
                    "failed_in_row": self.failed_in_row,
                    "next_train_attempt_at": self._next_train_attempt_at or None,
                    "job": self.job.to_dict() if self.job else None,
                    "awaiting_candidate": self.awaiting_candidate.to_dict() if self.awaiting_candidate else None,
                    "monitor": self.monitor.to_dict() if self.monitor else None,
                    "last_report": self.last_report.to_dict() if self.last_report else self.store.get("last_report"),
                    "heldout_cases": len(self.split.heldout), "unseen_cases": len(self.split.unseen),
                    "train_cases": len(self.split.train), "time": time.time(),
                    "replay_size": self.store.replay_count(), "gate_looks": self.gate_looks,
                    "vintage": self.vintage, "legacy_heldout_cases": len(self.legacy_heldout),
                    "alpha_budget": self.rules.look_alpha(), "max_looks": self.rules.max_looks,
                    "registry_size": len(self.store.registry(500))}
