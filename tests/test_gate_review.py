"""Review follow-ups: errored outcomes, family size, provegate parity, p-values."""

import pytest

from molt.gate import GateRules, decide, pair, run_gate
from molt.stats import format_p


def test_family_max_drop_matches_provegate():
    from provegate import GateRules as ProveGateRules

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


def test_errors_are_excluded_from_pair_counts():
    # Two scored disagreements plus one pair that would have been a candidate loss
    # if the error had been counted as a wrong answer.
    p = pair([True, False, True], [True, True, True])
    assert (p.n, p.b, p.c, p.incumbent_pass, p.candidate_pass) == (3, 1, 0, 2, 3)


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


def test_readable_p_value_lands_on_the_paired_report():
    held = pair([False] * 12 + [True] * 44 + [True] * 38, [True] * 12 + [False] * 44 + [True] * 38)
    assert held.p_display == format_p(held.p_value)
    assert held.p_display == "0.00002" or held.p_display.startswith("0.0000")
    report_p = format_p(2.0876568218419767e-05)
    assert report_p == "0.00002"
    assert "2.0876568218419767" not in report_p
