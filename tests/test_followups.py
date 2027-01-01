"""Follow-up checks from the gate rejection: failure reasons, perturbation,
replay mix, alpha budget, family floor, registry, and collapse diagnostics."""

import pytest

from molt import dataset, diagnose, factory, gate, perturb, shopdb, workload
from molt.gate import GateRules, decide, pair
from molt.stats import mcnemar_exact
from molt.store import Store


def test_failure_kind_splits_wrong_rows_from_execution():
    assert diagnose.failure_kind("ok", True) == "ok"
    assert diagnose.failure_kind("wrong_result") == "wrong_rows"
    assert diagnose.failure_kind("mismatch") == "wrong_rows"
    for reason in ("no_sql", "unsafe", "sql_error", "timeout", "empty"):
        assert diagnose.failure_kind(reason) == "execution_failure"
    assert diagnose.failure_kind("model_error") == "errored"
    assert diagnose.failure_kind("errored") == "errored"


def test_gate_logs_why_each_question_failed():
    from molt.models import SIM_BASE_SKILL, SimModel

    m = factory.build("sim", db_path=":memory:")
    idx = {c.question: c for c in m.cases}
    inc = SimModel("sim/base", SIM_BASE_SKILL, idx, price=(0.07, 0.25))
    worse = {f: max(0.0, p - 0.4) for f, p in SIM_BASE_SKILL.items()}
    cand = SimModel("sim/worse", worse, idx, price=(0.07, 0.25))
    cand.cases = idx
    # Force one family to fail with a query that never runs, and leave others as wrong rows.
    orig = cand.complete

    def complete(instructions, prompt):
        q = prompt.rsplit("Question:", 1)[-1].strip()
        case = idx[q]
        if case.family == "category_mom":
            from molt.models import Completion
            return Completion("```sql\nSELECT nope FROM missing\n```", cand.name, 8, 8, 1.0, "sim", True)
        return orig(instructions, prompt)

    cand.complete = complete
    rep = gate.run_gate(m.conn, inc, cand, m.split.heldout, m.split.unseen, m.gold, teacher_cost=0.001)
    d = rep.to_dict()
    held_cases = [r for r in d["per_case"] if r["split"] == "heldout"]
    assert held_cases
    assert all("candidate_reason" in r and "candidate_kind" in r for r in held_cases)
    mom = [r for r in held_cases if r["family"] == "category_mom" and not r["candidate"]]
    assert mom and all(r["candidate_kind"] == "execution_failure" for r in mom)
    assert all(r["candidate_reason"] == "sql_error" for r in mom)
    summary = d["failure_summary"]["heldout"]
    assert summary["execution_failure"] >= len(mom)
    assert summary["wrong_rows"] + summary["execution_failure"] + summary["errored"] + summary["ok"] == summary["n"]
    fam = next(f for f in d["per_family"] if f["family"] == "category_mom" and not f["unseen"])
    assert fam["candidate_execution_failure"] == len(mom)


def test_gold_fix_survives_one_row_change_and_hardcoded_answer_does_not():
    conn = shopdb.build()
    case = next(c for c in workload.generate(conn) if c.family == "mom_growth")
    gold_rows, err, _ = __import__("molt.verifier", fromlist=["run"]).run(conn, case.gold_sql)
    assert err is None and gold_rows
    survived = perturb.survives(conn, case.gold_sql, case.gold_sql, ordered=case.ordered)
    assert survived["kept"] and survived["reason"] == "survived" and survived["gold_changed"]
    mom = next(c for c in workload.generate(conn) if c.family == "category_mom")
    mom_ok = perturb.survives(conn, mom.gold_sql, mom.gold_sql, ordered=mom.ordered)
    assert mom_ok["kept"] and mom_ok["reason"] == "survived" and mom_ok["gold_changed"]
    # A constant that matches the original answer cannot follow a real data change.
    value = gold_rows[0][0]
    hardcoded = f"SELECT {value}"
    dropped = perturb.survives(conn, case.gold_sql, hardcoded, ordered=case.ordered)
    assert dropped["gold_changed"] and not dropped["kept"]
    # The live database is unchanged after the check.
    again, err2, _ = __import__("molt.verifier", fromlist=["run"]).run(conn, case.gold_sql)
    assert err2 is None and again == gold_rows


def test_dataset_drops_fixes_that_fail_the_one_row_check():
    conn = shopdb.build()
    cases = workload.generate(conn)
    sp = workload.split(cases)
    case = sp.train[0]
    gold_rows = conn.execute(case.gold_sql).fetchall()
    hardcoded = f"SELECT {gold_rows[0][0]}"
    mistakes = [
        {"id": 1, "question": case.question, "case_id": case.id, "family": case.family, "fix_sql": case.gold_sql},
        {"id": 2, "question": sp.train[1].question, "case_id": sp.train[1].id, "family": sp.train[1].family,
         "fix_sql": hardcoded},
    ]
    by_id = {c.id: c for c in cases}
    kept = dataset.build(mistakes, sp.heldout + sp.unseen, conn=conn, cases_by_id=by_id)
    assert kept.dropped_perturb == 1
    assert len(kept.rows) == 1
    assert kept.mistake_ids == [1]


def test_replay_mix_targets_half_passes_and_half_fixes():
    fixes = [{"instruction": f"q{i}", "response": "fix", "family": "a", "kind": "fix"} for i in range(4)]
    passes = [{"instruction": f"p{i}", "response": "pass", "family": "b" if i % 2 else "a", "kind": "pass"}
              for i in range(10)]
    mixed = dataset.mix_replay(fixes, passes, 0.5)
    n_pass = sum(1 for r in mixed if r["kind"] == "pass")
    n_fix = sum(1 for r in mixed if r["kind"] == "fix")
    assert n_fix == 4 and n_pass == 4
    batch = dataset.build(
        [{"id": i, "question": f"fix question {i} about shops", "case_id": None, "family": "city_revenue",
          "fix_sql": "SELECT 1"} for i in range(4)],
        [],
        replay=[{"question": f"passing question {i} about stores", "case_id": None, "family": "mom_growth",
                 "sql": "SELECT 2"} for i in range(10)],
        pass_share=0.5,
    )
    assert batch.fix_rows == 4 and batch.replay_rows == 4
    assert len(batch.rows) == 8


def test_loop_records_passing_queries_and_previews_mix_without_training():
    m = factory.build("sim", db_path=":memory:", batch=10_000)
    for c in m.split.train[:40]:
        m.handle(c.question)
    assert m.store.replay_count() > 0
    preview = m.training_mix(0.5)
    assert preview["replay_available"] == m.store.replay_count()
    assert m.job is None
    if preview["fix_rows"]:
        assert preview["replay_rows"] == preview["fix_rows"] or preview["replay_available"] < preview["fix_rows"]


def test_vintage_zero_matches_original_split_and_later_vintage_is_fresh():
    cases = workload.generate()
    a = workload.split(cases, 0)
    b = workload.split(cases)  # default vintage 0
    assert [c.id for c in a.heldout] == [c.id for c in b.heldout]
    fresh = workload.split(cases, 1)
    assert {c.id for c in fresh.heldout} != {c.id for c in a.heldout}
    serving = workload.serving_split(cases, 1)
    exam = {c.id for c in workload.exam_cases(cases, (0, 1))}
    assert not ({c.id for c in serving.train} & exam)
    assert {c.id for c in a.heldout} <= exam and {c.id for c in fresh.heldout} <= exam
    # After a second look, vintage 1 must stay out of training. Dropping it
    # would leak questions the gate already used as a holdout.
    later = workload.serving_split(cases, 2)
    later_exam = {c.id for c in workload.exam_cases(cases, workload.used_vintages(2))}
    v1 = {c.id for c in fresh.heldout}
    assert v1 <= later_exam
    assert not (v1 & {c.id for c in later.train})
    assert workload.used_vintages(2) == (0, 1, 2)


def test_loop_keeps_prior_holdout_vintages_off_the_exam_and_out_of_mistakes():
    m = factory.build("sim", db_path=":memory:", batch=10_000)
    v1 = workload.split(m.cases, 1).heldout[0]
    m.gate_looks = 2
    m.vintage = 2
    m._apply_vintage()
    assert v1.id in m._exam_ids
    r = m.handle(v1.question)
    assert r["exam_case"] and r["mistake_id"] is None


def test_look_alpha_is_a_quarter_for_four_tries():
    rules = GateRules()
    assert rules.look_alpha() == pytest.approx(0.0125)
    # p ≈ 0.038 would pass a single 0.05 look and fails the per-retrain budget.
    assert mcnemar_exact(27, 13) == pytest.approx(0.03847730828420026)
    held = pair([False] * 27 + [True] * 13 + [True] * 54, [True] * 27 + [False] * 13 + [True] * 54)
    assert held.b == 27 and held.c == 13
    flat = pair([True] * 10, [True] * 10)
    d, reasons = decide(held, flat, GateRules())
    assert d == "inconclusive" and any("per-retrain" in r or "not under" in r for r in reasons)


def test_family_floor_rejects_a_collapsed_family_even_when_mcnemar_passes():
    # Sattyam Jain's example: 13 losses in one family, 27 wins elsewhere, p ≈ 0.038, +14.9 pts.
    # Use a single-look alpha of 0.05 so the floor, not the budget, is what rejects.
    n = 94
    inc = [False] * 27 + [True] * 13 + [True] * 54
    cand = [True] * 27 + [False] * 13 + [True] * 54
    held = pair(inc, cand)
    assert held.gain == pytest.approx(14 / 94)
    assert held.p_value == pytest.approx(0.03847730828420026)
    flat = pair([True] * 45, [True] * 45)
    families = [
        {"family": "wiped", "unseen": False, "split": "heldout", "n": 17,
         "incumbent_pass": 13, "candidate_pass": 0, "incumbent_rate": 13 / 17, "candidate_rate": 0.0},
        {"family": "gained", "unseen": False, "split": "heldout", "n": 77,
         "incumbent_pass": 54, "candidate_pass": 67, "incumbent_rate": 54 / 77, "candidate_rate": 67 / 77},
    ]
    rules = GateRules(max_looks=1)  # look alpha = 0.05, so McNemar alone would pass
    d, reasons = decide(held, flat, rules, per_family=families)
    assert d == "reject"
    assert any("per-family floor" in r and "wiped" in r for r in reasons)
    # Without the family breakdown the same scores promote under a 0.05 look.
    assert decide(held, flat, rules)[0] == "promote"


def test_legacy_vintage_drop_blocks_promotion():
    good = pair([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    flat = pair([True] * 30, [True] * 30)
    dropped = pair([True] * 20, [True] * 17 + [False] * 3)
    d, reasons = decide(good, flat, GateRules(), legacy=dropped)
    assert d == "reject" and any("previous holdout vintage" in r for r in reasons)


def test_registry_records_a_rejected_candidate_and_its_training_set():
    store = Store()
    rid = store.add_registry(
        decision="reject", candidate="molt", incumbent="gemma", run_id="run-1", dataset_id="data-1",
        vintage=0, legacy_vintage=0, looks_used=1, alpha_used=0.0125,
        mistake_ids=[1, 2], families={"category_mom": 10},
        training_rows=[{"id": 1, "family": "category_mom"}],
        report={"reasons": ["held-out gain"]},
    )
    rows = store.registry()
    assert rid and rows[0]["decision"] == "reject"
    assert rows[0]["run_id"] == "run-1" and rows[0]["dataset_id"] == "data-1"
    assert rows[0]["mistake_ids"] == [1, 2]
    assert rows[0]["families"]["category_mom"] == 10
    assert rows[0]["training_rows"][0]["family"] == "category_mom"


def test_same_wrong_answer_detects_inverted_policy_and_control_drop():
    per_case = []
    for i in range(8):
        per_case.append({
            "case": f"c{i}", "family": "category_mom",
            "incumbent": True, "candidate": False,
            "incumbent_reason": "ok", "candidate_reason": "wrong_result",
            "incumbent_kind": "ok", "candidate_kind": "wrong_rows",
            "candidate_rows": [[-12.5]], "incumbent_rows": [[3.1]],
        })
    for i in range(6):
        per_case.append({
            "case": f"f{i}", "family": "median_spend",
            "incumbent": True, "candidate": False,
            "incumbent_reason": "ok", "candidate_reason": "wrong_result",
            "candidate_rows": [[i]], "incumbent_rows": [[100 + i]],
        })
    mom = diagnose.same_wrong_answer(per_case, "category_mom")
    assert mom["pattern"] == "inverted_policy" and mom["taught"] == "taught_contradiction"
    med = diagnose.same_wrong_answer(per_case, "median_spend")
    assert med["pattern"] == "forgetting"
    unseen = pair([True] * 45, [True] * 40 + [False] * 5)
    control = diagnose.control_condition(unseen)
    assert control["failed"] and control["incumbent_pass"] == 45 and control["candidate_pass"] == 40
    noise = diagnose.control_condition(pair([True] * 45, [True] * 42 + [False] * 3))
    assert not noise["failed"]
    families = [
        {"family": "category_mom", "unseen": False, "n": 8, "incumbent_pass": 8, "candidate_pass": 0},
        {"family": "median_spend", "unseen": False, "n": 6, "incumbent_pass": 6, "candidate_pass": 0},
    ]
    diag = diagnose.diagnose_report(per_case, families, unseen)
    assert diag["control_condition"]["failed"]
    patterns = {f["family"]: f["pattern"] for f in diag["collapsed_families"]}
    assert patterns["category_mom"] == "inverted_policy"
    assert patterns["median_spend"] == "forgetting"


def test_loop_writes_a_registry_row_when_the_gate_decides():
    m = factory.build("sim", db_path=":memory:", batch=30)
    from molt import traffic
    for c in traffic.stream(m.split, 300):
        m.handle(c.question)
        if m.job:
            m.tick()
        if m.store.registry():
            break
    rows = m.store.registry()
    assert rows, "a finished sim run should leave a registry row"
    assert rows[0]["decision"] in ("promote", "reject")
    assert rows[0]["looks_used"] == 1
    assert rows[0]["vintage"] == 0
    assert "training_rows" in rows[0]


def test_run_gate_includes_diagnostics_and_second_vintage_fields():
    from molt.models import SIM_BASE_SKILL, SimModel

    m = factory.build("sim", db_path=":memory:")
    idx = {c.question: c for c in m.cases}
    inc = SimModel("sim/base", SIM_BASE_SKILL, idx, price=(0.07, 0.25))
    better_skill = {f: min(0.95, p + 0.25) for f, p in SIM_BASE_SKILL.items()}
    cand = SimModel("sim/better", better_skill, idx, price=(0.07, 0.25))
    legacy = workload.split(m.cases, 0).heldout
    fresh = workload.split(m.cases, 1).heldout
    gold = {c.id: m.gold[c.id] for c in m.cases}
    rep = gate.run_gate(m.conn, inc, cand, fresh, m.split.unseen, gold, teacher_cost=0.001,
                        legacy_heldout=legacy, vintage=1, looks_used=2)
    d = rep.to_dict()
    assert d["vintage"] == 1 and d["looks_used"] == 2
    assert d["legacy_heldout"]["n"] == len(legacy)
    assert d["heldout"]["n"] == len(fresh)
    assert "control_condition" in d["diagnostics"]
    assert d["exam"]["heldout_ids"] == [c.id for c in fresh]
    assert d["exam"]["legacy_heldout_ids"] == [c.id for c in legacy]
    assert any(r["split"] == "legacy" for r in d["per_case"])
