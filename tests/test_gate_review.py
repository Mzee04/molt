"""Review follow-ups: errored outcomes, family size, provegate parity, p-values."""

import pytest

from molt.gate import GateRules, decide, pair, run_gate
from molt.stats import format_p


def test_family_max_drop_matches_provegate():
    import provegate
    from provegate import GateRules as ProveGateRules

    assert provegate.__version__ == "0.3.1"
    assert GateRules().family_max_drop == ProveGateRules().family_margin == 0.20
    assert GateRules().min_family_n == ProveGateRules().min_family_size == 5


def test_one_question_family_cannot_veto():
    good = pair([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    flat = pair([True] * 30, [True] * 30)
    families = [
        {"family": "tiny", "unseen": False, "split": "heldout", "n": 1,
         "incumbent_pass": 1, "candidate_pass": 0, "incumbent_rate": 1.0, "candidate_rate": 0.0,
         "delta": -1.0, "b": 0, "c": 1},
        {"family": "gained", "unseen": False, "split": "heldout", "n": 61,
         "incumbent_pass": 50, "candidate_pass": 62, "incumbent_rate": 50 / 61, "candidate_rate": 62 / 61,
         "delta": 12 / 61, "b": 12, "c": 0},
    ]
    d, reasons = decide(good, flat, GateRules(max_looks=1), per_family=families)
    assert d == "promote"
    assert not any("tiny" in r and "per-family floor failed" in r for r in reasons)


def test_large_family_drop_still_rejects():
    good = pair([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    flat = pair([True] * 30, [True] * 30)
    families = [
        {"family": "wiped", "unseen": False, "split": "heldout", "n": 17,
         "incumbent_pass": 13, "candidate_pass": 0, "incumbent_rate": 13 / 17, "candidate_rate": 0.0,
         "delta": -13 / 17, "b": 0, "c": 13},
    ]
    d, reasons = decide(good, flat, GateRules(max_looks=1), per_family=families)
    assert d == "reject" and any("per-family floor" in r and "wiped" in r for r in reasons)


def test_error_rate_above_threshold_refuses_promote_or_reject():
    good = pair([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    flat = pair([True] * 30, [True] * 30)
    d, reasons = decide(good, flat, GateRules(), error_rate=0.10, n_errored=10, n_attempted=100)
    assert d == "inconclusive"
    assert any("will not decide" in r or "will not promote or reject" in r for r in reasons)


def test_error_refusal_wins_over_a_previous_vintage_drop():
    good = pair([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    flat = pair([True] * 30, [True] * 30)
    dropped = pair([True] * 20, [True] * 17 + [False] * 3)
    d, reasons = decide(
        good, flat, GateRules(), legacy=dropped, error_rate=0.10, n_errored=10, n_attempted=100,
    )
    assert d == "inconclusive"
    assert any("will not decide" in r for r in reasons)
    assert not any("fresh set alone is not enough" in r for r in reasons)


def test_errors_are_excluded_from_pair_counts():
    from molt.gate import _cases_from_rows
    from provegate import check

    irows = [
        {"case": "a", "family": "held", "passed": True, "errored": False, "sql": "SELECT 1", "reason": "ok"},
        {"case": "b", "family": "held", "passed": False, "errored": False, "sql": "SELECT 1", "reason": "wrong_result"},
        {"case": "c", "family": "held", "passed": True, "errored": False, "sql": "SELECT 1", "reason": "ok"},
    ]
    crows = [
        {"case": "a", "family": "held", "passed": True, "errored": False, "sql": "SELECT 1", "reason": "ok"},
        {"case": "b", "family": "held", "passed": True, "errored": False, "sql": "SELECT 1", "reason": "ok"},
        # This pair would be a candidate loss if the provider error were scored as a miss.
        {"case": "c", "family": "held", "passed": False, "errored": True, "sql": None, "reason": "model_error"},
    ]
    decision = check(_cases_from_rows(irows, crows, split="heldout"))
    assert decision.n_errored == 1
    assert decision.heldout.n == 2
    assert decision.heldout.wins == 1
    assert decision.heldout.losses == 0
    assert decision.heldout.current_pass == 1
    assert decision.heldout.candidate_pass == 2


def test_sql_that_never_ran_stays_a_scored_failure():
    from molt.gate import _cases_from_rows
    from provegate import check

    for reason in ("sql_error", "timeout", "no_sql", "unsafe"):
        irows = [
            {"case": f"ok{i}", "family": "held", "passed": True, "errored": False,
             "sql": "SELECT 1", "reason": "ok"}
            for i in range(8)
        ]
        crows = [
            {"case": f"ok{i}", "family": "held", "passed": True, "errored": False,
             "sql": "SELECT 1", "reason": "ok"}
            for i in range(8)
        ]
        irows.append({"case": "bad", "family": "held", "passed": True, "errored": False,
                      "sql": "SELECT 1", "reason": "ok"})
        crows.append({"case": "bad", "family": "held", "passed": False, "errored": False,
                      "sql": "SELECT nope", "reason": reason})
        decision = check(_cases_from_rows(irows, crows, split="heldout"))
        assert decision.n_errored == 0
        assert decision.heldout.n == 9
        assert decision.heldout.losses == 1
        # Dict records with the same reason must also stay scored under 0.3.1.
        raw = check([
            {"case_id": row.case_id, "family": row.family, "current_passed": row.current_passed,
             "candidate_passed": row.candidate_passed, "candidate_reason": row.candidate_reason,
             "split": "heldout"}
            for row in _cases_from_rows(irows, crows, split="heldout")
        ])
        assert raw.n_errored == 0
        assert raw.heldout.losses == 1


def test_run_gate_marks_provider_errors_as_errored_and_refuses_when_many():
    from molt import factory
    from molt.models import SIM_BASE_SKILL, Completion, SimModel

    m = factory.build("sim", db_path=":memory:")
    idx = {c.question: c for c in m.cases}
    inc = SimModel("sim/base", SIM_BASE_SKILL, idx, price=(0.07, 0.25))
    cand = SimModel("sim/cand", SIM_BASE_SKILL, idx, price=(0.07, 0.25))

    def boom(instructions, prompt):
        raise TimeoutError("provider timed out")

    cand.complete = boom
    rules = GateRules(max_error_rate=0.05)
    rep = run_gate(m.conn, inc, cand, m.split.heldout, m.split.unseen, m.gold, teacher_cost=0.001, rules=rules)
    assert rep.decision == "inconclusive"
    assert any("will not decide" in r or "errored" in r for r in reasons_of(rep))
    held = [r for r in rep.per_case if r["split"] == "heldout"]
    assert held and all(r["candidate_outcome"] == "errored" for r in held)
    assert all(r["candidate_kind"] == "errored" for r in held)
    assert rep.heldout.n == 0
    assert rep.errors["error_rate"] > 0.05
    assert "e-0" in rep.heldout.p_display or rep.heldout.p_display in {"1", "0", "unknown"} or "." in rep.heldout.p_display


def reasons_of(rep):
    return rep.reasons


def test_recorded_live_exam_still_rejects_through_provegate():
    import json
    from pathlib import Path
    from provegate import check

    rec = json.loads(Path("runs/real-20261229.json").read_text())
    rows = rec["status"]["last_report"]["per_case"]
    decision = check(
        [{"case_id": r["case"], "family": r["family"], "current_passed": r["incumbent"],
          "candidate_passed": r["candidate"]} for r in rows],
        never_trained_families=["busiest_weekday", "distinct_products"],
        attempt=1,
    )
    # The recording stores never-trained aggregates, not per-case unseen rows.
    # Held-out 25/94 vs 57/94 is enough for REJECT even without those rows.
    assert decision.heldout.current_pass == 57
    assert decision.heldout.candidate_pass == 25
    assert decision.decision == "REJECT"


def test_later_look_counts_never_trained_errors_once():
    from molt import factory, workload
    from molt.models import SIM_BASE_SKILL, SimModel

    m = factory.build("sim", db_path=":memory:")
    idx = {c.question: c for c in m.cases}
    inc = SimModel("sim/base", SIM_BASE_SKILL, idx, price=(0.07, 0.25))
    cand = SimModel("sim/cand", SIM_BASE_SKILL, idx, price=(0.07, 0.25))
    timeout_qs = {c.question for c in m.split.unseen[:6]}
    orig = cand.complete

    def complete(instructions, prompt):
        q = prompt.rsplit("Question:", 1)[-1].strip()
        if q in timeout_qs:
            raise TimeoutError("provider timed out")
        return orig(instructions, prompt)

    cand.complete = complete
    gold = {c.id: m.gold[c.id] for c in m.cases}
    first = run_gate(m.conn, inc, cand, m.split.heldout, m.split.unseen, gold, teacher_cost=0.001)
    legacy = workload.split(m.cases, 0).heldout
    fresh = workload.split(m.cases, 1).heldout
    later = run_gate(
        m.conn, inc, cand, fresh, m.split.unseen, gold, teacher_cost=0.001,
        legacy_heldout=legacy, vintage=1, looks_used=2,
    )
    assert first.errors["n_errored"] == 6
    assert first.errors["n_attempted"] == len(m.split.heldout) + len(m.split.unseen)
    assert first.errors["error_rate"] < 0.05
    assert later.errors["n_errored"] == 6
    assert later.errors["n_attempted"] == len(fresh) + len(m.split.unseen) + len(legacy)
    assert later.errors["error_rate"] < 0.05
    assert not any("will not decide" in r for r in later.reasons)
    # Vintage reasons from the previous holdout exam must survive the dual look.
    assert any(r.startswith("second-vintage holdout") for r in later.reasons)
    assert any("held-out gain is" in r and f"/{len(legacy)}" in r for r in later.reasons)


def test_readable_p_value_lands_on_the_paired_report():
    held = pair([False] * 12 + [True] * 44 + [True] * 38, [True] * 12 + [False] * 44 + [True] * 38)
    assert held.p_display == format_p(held.p_value)
    assert held.p_display == "0.00002" or held.p_display.startswith("0.0000")
    report_p = format_p(2.0876568218419767e-05)
    assert report_p == "0.00002"
    assert "2.0876568218419767" not in report_p
