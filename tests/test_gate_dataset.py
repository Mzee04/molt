import csv

import pytest

from molt import dataset, gate, workload
from molt.gate import GateRules, decide, pair


def test_pair_counts():
    p = pair([True, False, False, True, False], [True, True, True, False, False])
    assert (p.n, p.b, p.c, p.incumbent_pass, p.candidate_pass) == (5, 2, 1, 2, 3)
    assert p.gain == pytest.approx(0.2)


def test_promote_needs_gain_significance_and_no_regression():
    good = pair([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    flat = pair([True] * 30, [True] * 30)
    assert decide(good, flat, GateRules())[0] == "promote"
    small = pair([False] * 1 + [True] * 60, [True] * 1 + [True] * 60)
    assert decide(small, flat, GateRules())[0] == "inconclusive"
    noisy = pair([False] * 3 + [True] * 2 + [True] * 10, [True] * 3 + [False] * 2 + [True] * 10)
    d, reasons = decide(noisy, flat, GateRules())
    assert d == "inconclusive" and any("McNemar" in r and "not under" in r for r in reasons)
    worse = pair([True] * 20, [True] * 17 + [False] * 3)
    d, reasons = decide(good, worse, GateRules())
    assert d == "reject" and any("dropped" in r for r in reasons)


def _m(i, q, case_id=None, fam="city_revenue"):
    return {"id": i, "question": q, "case_id": case_id, "family": fam, "fix_sql": "SELECT 1"}


def test_batch_drops_exam_cases_and_near_copies():
    cases = workload.generate()
    sp = workload.split(cases)
    exam = sp.heldout + sp.unseen
    h = sp.heldout[0]
    ms = [_m(1, h.question, h.id),                                      # exam case by id
          _m(2, h.question.upper() + "  ", None),                        # same text, different case
          _m(3, sp.train[0].question, sp.train[0].id, sp.train[0].family),
          _m(4, sp.train[0].question, sp.train[0].id, sp.train[0].family),  # repeat: collapsed
          _m(5, sp.train[1].question, sp.train[1].id, sp.train[1].family)]
    b = dataset.build(ms, exam)
    assert b.dropped_exact == 1 and b.dropped_near == 1
    assert len(b.rows) == 2 and b.mistake_ids == [3, 4, 5]
    assert all(r["instruction"].endswith(sp.train[i].question) for i, r in enumerate(b.rows))


def test_same_template_with_new_values_is_not_a_near_copy():
    sp = workload.split(workload.generate())
    exam = sp.heldout + sp.unseen
    kept = dataset.build([_m(i, c.question, c.id, c.family) for i, c in enumerate(sp.train)], exam)
    assert len(kept.rows) == len(sp.train)


def test_augmentation_matches_adaption_quickstart():
    # 20,000-row example in the docs: domain to 20,000, general 40% of the total
    assert dataset.augmentation_for(40) == (960, 667)
    assert dataset.augmentation_for(1500) == (0, 1000)
    b = dataset.build([_m(1, "a question nobody asks", None)], [])
    assert b.effective_rows >= dataset.MIN_EFFECTIVE_ROWS


def test_csv_has_the_mapped_columns(tmp_path):
    b = dataset.build([_m(1, "Which store is biggest?", None)], [])
    p = dataset.write_csv(b, tmp_path / "x.csv")
    rows = list(csv.DictReader(open(p)))
    assert list(rows[0]) == ["instruction", "response"] and rows[0]["response"].startswith("```sql")


def test_run_gate_includes_per_family_breakdown():
    from molt import factory, verifier
    from molt.models import SIM_BASE_SKILL, SimModel

    m = factory.build("sim", db_path=":memory:")
    idx = {c.question: c for c in m.cases}
    inc = SimModel("sim/base", SIM_BASE_SKILL, idx, price=(0.07, 0.25))
    better_skill = {f: min(0.95, p + 0.25) for f, p in SIM_BASE_SKILL.items()}
    cand = SimModel("sim/better", better_skill, idx, price=(0.07, 0.25))
    rep = gate.run_gate(m.conn, inc, cand, m.split.heldout, m.split.unseen, m.gold, teacher_cost=0.001)
    d = rep.to_dict()
    pf = d["per_family"]
    assert pf
    held_rows = [r for r in pf if not r["unseen"]]
    unseen_rows = [r for r in pf if r["unseen"]]
    assert sum(r["n"] for r in held_rows) == rep.heldout.n
    assert sum(r["n"] for r in unseen_rows) == rep.unseen.n
    assert {r["family"] for r in unseen_rows} == set(workload.UNSEEN_FAMILIES)
    for r in pf:
        assert r["delta"] == pytest.approx(r["candidate_rate"] - r["incumbent_rate"])
