"""The gate: a new model goes live only if it beats the current one on cases
it never trained on.

Both models answer the same held-out cases, so the comparison is paired and
the right test is McNemar's exact test on the cases where they disagree. The
gate also checks two families that never appear in training, so a model that
learned the training cases by heart and got worse elsewhere is stopped.

Each retrain spends a fixed slice of alpha (alpha / max_looks). A later
retrain is judged on a fresh held-out vintage; the original set stays as a
second vintage and is reported beside it. No held-out family may drop past
the per-family floor, even when overall McNemar looks good.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from . import agent, diagnose, verifier
from .stats import mcnemar_exact, wilson


@dataclass
class GateRules:
    alpha: float = 0.05          # total McNemar budget across retrains
    min_gain: float = 0.03       # absolute pass-rate gain needed on the held-out set
    unseen_margin: float = 0.05  # largest drop allowed on never-trained families
    family_max_drop: float = 0.20  # largest pass-rate drop allowed inside one held-out family
    max_looks: int = 4           # retrains that share the alpha budget
    vintage_margin: float = 0.05  # largest drop allowed on the previous holdout vintage

    def look_alpha(self) -> float:
        """Fixed per-retrain budget, e.g. 0.05 / 4 = 0.0125."""
        looks = max(1, int(self.max_looks))
        return self.alpha / looks


@dataclass
class Paired:
    n: int
    incumbent_pass: int
    candidate_pass: int
    b: int                       # candidate right, incumbent wrong
    c: int                       # incumbent right, candidate wrong
    p_value: float
    incumbent_rate: float
    candidate_rate: float
    incumbent_ci: tuple[float, float]
    candidate_ci: tuple[float, float]

    @property
    def gain(self) -> float:
        return self.candidate_rate - self.incumbent_rate


def pair(inc: list[bool], cand: list[bool]) -> Paired:
    assert len(inc) == len(cand)
    n = len(inc)
    b = sum(1 for i, c in zip(inc, cand) if c and not i)
    c_ = sum(1 for i, c in zip(inc, cand) if i and not c)
    ip, cp = sum(inc), sum(cand)
    return Paired(n, ip, cp, b, c_, mcnemar_exact(b, c_),
                  ip / n if n else 0.0, cp / n if n else 0.0, wilson(ip, n), wilson(cp, n))


@dataclass
class GateReport:
    incumbent: str
    candidate: str
    heldout: Paired
    unseen: Paired
    incumbent_cost_per_task: float | None   # cascade cost: model + big-model fallback when it fails
    candidate_cost_per_task: float | None
    decision: str                            # promote | reject
    reasons: list[str] = field(default_factory=list)
    mode: str = "live"
    per_case: list[dict] = field(default_factory=list)
    per_family: list[dict] = field(default_factory=list)
    failure_summary: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    legacy_heldout: Paired | None = None
    vintage: int = 0
    legacy_vintage: int = 0
    alpha_used: float = 0.05
    looks_used: int = 1
    exam: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["heldout"]["gain"] = self.heldout.gain
        d["unseen"]["gain"] = self.unseen.gain
        if self.legacy_heldout is not None:
            d["legacy_heldout"]["gain"] = self.legacy_heldout.gain
        return d


def _workers() -> int:
    return max(1, int(os.environ.get("MOLT_WORKERS", "4")))


def _short_rows(rows) -> list | None:
    if not rows:
        return None
    return [list(r) if isinstance(r, tuple) else r for r in rows[:8]]


def score(conn, model, cases, gold_cache) -> tuple[list[bool], list[float | None], list[dict]]:
    """Ask the model every case (calls run in parallel), then check each answer.

    Checks run one at a time on the shared database connection. Each row
    records why a question failed: wrong rows, or SQL that never ran.
    """
    passes, costs, rows = [], [], []
    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        attempts = list(pool.map(lambda c: agent.attempt(model, c.question), cases))
    for case, a in zip(cases, attempts):
        v = agent.check(conn, a, gold_rows=gold_cache[case.id], ordered=case.ordered)
        passes.append(v.passed)
        costs.append(a.cost)
        rows.append({
            "case": case.id, "family": case.family, "passed": v.passed, "reason": v.reason,
            "kind": diagnose.failure_kind(v.reason, v.passed), "sql": a.sql,
            "rows": _short_rows(v.rows), "error": v.error,
        })
    return passes, costs, rows


def _family_breakdown(irows: list[dict], crows: list[dict], *, unseen: bool, vintage: int | None = None) -> list[dict]:
    grouped: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for a, b in zip(irows, crows):
        grouped[a["family"]].append((a, b))
    out = []
    for fam, pairs in grouped.items():
        n = len(pairs)
        ip = sum(1 for i, _ in pairs if i["passed"])
        cp = sum(1 for _, c in pairs if c["passed"])
        b_cnt = sum(1 for i, c in pairs if c["passed"] and not i["passed"])
        c_cnt = sum(1 for i, c in pairs if i["passed"] and not c["passed"])
        ir = ip / n if n else 0.0
        cr = cp / n if n else 0.0
        cand_wrong = sum(1 for _, c in pairs if c.get("kind") == "wrong_rows")
        cand_exec = sum(1 for _, c in pairs if c.get("kind") == "execution_failure")
        row = {
            "family": fam,
            "split": "unseen" if unseen else "heldout",
            "unseen": unseen,
            "n": n,
            "incumbent_pass": ip,
            "candidate_pass": cp,
            "incumbent_rate": ir,
            "candidate_rate": cr,
            "delta": cr - ir,
            "b": b_cnt,
            "c": c_cnt,
            "candidate_wrong_rows": cand_wrong,
            "candidate_execution_failure": cand_exec,
        }
        if vintage is not None:
            row["vintage"] = vintage
        out.append(row)
    out.sort(key=lambda r: (-r["delta"], r["family"]))
    return out


def _cascade_cost(passes, costs, teacher_cost):
    if teacher_cost is None or any(c is None for c in costs) or not costs:
        return None
    total = sum(c + (0 if p else teacher_cost) for p, c in zip(passes, costs))
    return total / len(costs)


def _pair_cases(irows: list[dict], crows: list[dict], *, split: str, vintage: int) -> list[dict]:
    out = []
    for a, b in zip(irows, crows):
        out.append({
            "case": a["case"], "family": a["family"], "split": split, "vintage": vintage,
            "incumbent": a["passed"], "candidate": b["passed"],
            "incumbent_reason": a["reason"], "candidate_reason": b["reason"],
            "incumbent_kind": a["kind"], "candidate_kind": b["kind"],
            "incumbent_sql": a.get("sql"), "candidate_sql": b.get("sql"),
            "incumbent_rows": a.get("rows"), "candidate_rows": b.get("rows"),
            "incumbent_error": a.get("error"), "candidate_error": b.get("error"),
        })
    return out


def decide(held: Paired, unseen: Paired, rules: GateRules, *,
           per_family: list[dict] | None = None,
           legacy: Paired | None = None,
           looks_used: int = 1) -> tuple[str, list[str]]:
    reasons, ok = [], True
    alpha = rules.look_alpha()
    if looks_used > rules.max_looks:
        ok = False
        reasons.append(f"alpha budget exhausted after {rules.max_looks} retrains "
                       f"(each look spends {alpha:.4g} of {rules.alpha})")
    if held.gain < rules.min_gain:
        ok = False
        reasons.append(f"held-out gain {held.gain:+.1%} is under the required {rules.min_gain:.0%}")
    else:
        reasons.append(f"held-out gain {held.gain:+.1%} meets the required {rules.min_gain:.0%}")
    if held.p_value >= alpha:
        ok = False
        reasons.append(f"McNemar p = {held.p_value:.3g} on {held.b + held.c} disagreements is not under {alpha:.4g} "
                       f"(per-retrain budget {rules.alpha}/{rules.max_looks})")
    elif held.gain < 0:
        # significant, but the wrong way round: the trained model lost more of the disagreements
        reasons.append(f"McNemar p = {held.p_value:.3g} on {held.b + held.c} disagreements, "
                       f"but the trained model lost more of them ({held.c} to {held.b})")
    else:
        reasons.append(f"McNemar p = {held.p_value:.3g} on {held.b + held.c} disagreements "
                       f"(per-retrain alpha {alpha:.4g})")
    if unseen.gain < -rules.unseen_margin:
        ok = False
        reasons.append(f"never-trained families dropped by {-unseen.gain:.1%}, past the {rules.unseen_margin:.0%} limit")
    else:
        reasons.append(f"never-trained families changed {unseen.gain:+.1%}, within the {rules.unseen_margin:.0%} limit")
    if unseen.candidate_pass < unseen.incumbent_pass:
        reasons.append(
            f"control condition: never-trained families went "
            f"{unseen.incumbent_pass}/{unseen.n} → {unseen.candidate_pass}/{unseen.n}"
        )
    if per_family:
        for fam in per_family:
            if fam.get("unseen") or fam.get("split") == "legacy":
                continue
            drop = fam["incumbent_rate"] - fam["candidate_rate"]
            if drop > rules.family_max_drop:
                ok = False
                reasons.append(
                    f"family {fam['family']} dropped {drop:.1%} "
                    f"({fam['incumbent_pass']}/{fam['n']} → {fam['candidate_pass']}/{fam['n']}), "
                    f"past the {rules.family_max_drop:.0%} per-family floor"
                )
    if legacy is not None and legacy.n and legacy is not held:
        if legacy.gain < -rules.vintage_margin:
            ok = False
            reasons.append(
                f"previous holdout vintage dropped by {-legacy.gain:.1%}, past the "
                f"{rules.vintage_margin:.0%} limit (fresh set alone is not enough)"
            )
        else:
            reasons.append(
                f"previous holdout vintage changed {legacy.gain:+.1%}, within the "
                f"{rules.vintage_margin:.0%} limit"
            )
    return ("promote" if ok else "reject"), reasons


def run_gate(conn, incumbent, candidate, heldout, unseen, gold_cache, teacher_cost: float | None,
             rules: GateRules | None = None, *, legacy_heldout=None, vintage: int = 0,
             looks_used: int = 1) -> GateReport:
    rules = rules or GateRules()
    ih, ihc, irows = score(conn, incumbent, heldout, gold_cache)
    ch, chc, crows = score(conn, candidate, heldout, gold_cache)
    iu, iuc, iunseen = score(conn, incumbent, unseen, gold_cache)
    cu, cuc, cunseen = score(conn, candidate, unseen, gold_cache)
    held, uns = pair(ih, ch), pair(iu, cu)

    legacy_pair = None
    legacy_cases = []
    il = cl = None
    legacy_irows = legacy_crows = None
    same_legacy = (
        legacy_heldout is None
        or [c.id for c in legacy_heldout] == [c.id for c in heldout]
    )
    if not same_legacy:
        _, _, legacy_irows = score(conn, incumbent, legacy_heldout, gold_cache)
        _, _, legacy_crows = score(conn, candidate, legacy_heldout, gold_cache)
        il = [r["passed"] for r in legacy_irows]
        cl = [r["passed"] for r in legacy_crows]
        legacy_pair = pair(il, cl)
        legacy_cases = _pair_cases(legacy_irows, legacy_crows, split="legacy", vintage=0)
    else:
        legacy_pair = held

    per_case = (
        _pair_cases(irows, crows, split="heldout", vintage=vintage)
        + _pair_cases(iunseen, cunseen, split="unseen", vintage=vintage)
        + legacy_cases
    )
    # Diagnostics and the family floor look at the fresh held-out set plus unseen.
    fresh_cases = [r for r in per_case if r["split"] != "legacy"]
    per_family = (
        _family_breakdown(irows, crows, unseen=False, vintage=vintage)
        + _family_breakdown(iunseen, cunseen, unseen=True, vintage=vintage)
    )
    if not same_legacy:
        for row in _family_breakdown(legacy_irows, legacy_crows, unseen=False, vintage=0):
            row["split"] = "legacy"
            per_family.append(row)

    decision, reasons = decide(held, uns, rules, per_family=per_family, legacy=legacy_pair,
                               looks_used=looks_used)
    diagnostics = diagnose.diagnose_report(fresh_cases, [f for f in per_family if f.get("split") != "legacy"], uns)
    failure = {
        "heldout": diagnose.failure_summary(
            [r for r in per_case if r["split"] == "heldout"], side="candidate"),
        "unseen": diagnose.failure_summary(
            [r for r in per_case if r["split"] == "unseen"], side="candidate"),
    }
    mode = "sim" if "sim" in (incumbent.mode, candidate.mode) else "live"
    exam = {
        "vintage": vintage,
        "legacy_vintage": 0,
        "heldout_ids": [c.id for c in heldout],
        "legacy_heldout_ids": [c.id for c in (legacy_heldout or heldout)],
        "unseen_ids": [c.id for c in unseen],
        "looks_used": looks_used,
        "alpha_used": rules.look_alpha(),
    }
    costs_i = ih + iu + (il or [])
    costs_c = ch + cu + (cl or [])
    cost_i = ihc + iuc
    cost_c = chc + cuc
    return GateReport(
        incumbent.name, candidate.name, held, uns,
        _cascade_cost(costs_i if il is None else ih + iu, cost_i, teacher_cost),
        _cascade_cost(costs_c if cl is None else ch + cu, cost_c, teacher_cost),
        decision, reasons, mode, per_case, per_family, failure, diagnostics,
        None if same_legacy else legacy_pair, vintage, 0, rules.look_alpha(), looks_used, exam,
    )
