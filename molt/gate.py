"""The gate: a new model goes live only if it beats the current one on cases
it never trained on.

Both models answer the same held-out cases, so the comparison is paired and
the right test is McNemar's exact test on the cases where they disagree. The
gate also checks two families that never appear in training, so a model that
learned the training cases by heart and got worse elsewhere is stopped.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from . import agent, verifier
from .stats import mcnemar_exact, wilson


@dataclass
class GateRules:
    alpha: float = 0.05          # McNemar significance on the held-out set
    min_gain: float = 0.03       # absolute pass-rate gain needed on the held-out set
    unseen_margin: float = 0.05  # largest drop allowed on never-trained families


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

    def to_dict(self) -> dict:
        d = asdict(self)
        d["heldout"]["gain"] = self.heldout.gain
        d["unseen"]["gain"] = self.unseen.gain
        return d


def _workers() -> int:
    return max(1, int(os.environ.get("MOLT_WORKERS", "4")))


def score(conn, model, cases, gold_cache) -> tuple[list[bool], list[float | None], list[dict]]:
    """Ask the model every case (calls run in parallel), then check each answer.

    Checks run one at a time on the shared database connection.
    """
    passes, costs, rows = [], [], []
    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        attempts = list(pool.map(lambda c: agent.attempt(model, c.question), cases))
    for case, a in zip(cases, attempts):
        v = agent.check(conn, a, gold_rows=gold_cache[case.id], ordered=case.ordered)
        passes.append(v.passed)
        costs.append(a.cost)
        rows.append({"case": case.id, "family": case.family, "passed": v.passed, "reason": v.reason})
    return passes, costs, rows


def _family_breakdown(irows: list[dict], crows: list[dict], *, unseen: bool) -> list[dict]:
    grouped: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for a, b in zip(irows, crows):
        grouped[a["family"]].append((bool(a["passed"]), bool(b["passed"])))
    out = []
    for fam, pairs in grouped.items():
        n = len(pairs)
        ip = sum(1 for i, _ in pairs if i)
        cp = sum(1 for _, c in pairs if c)
        b_cnt = sum(1 for i, c in pairs if c and not i)
        c_cnt = sum(1 for i, c in pairs if i and not c)
        ir = ip / n if n else 0.0
        cr = cp / n if n else 0.0
        out.append({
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
        })
    out.sort(key=lambda r: (-r["delta"], r["family"]))
    return out


def _cascade_cost(passes, costs, teacher_cost):
    if teacher_cost is None or any(c is None for c in costs) or not costs:
        return None
    total = sum(c + (0 if p else teacher_cost) for p, c in zip(passes, costs))
    return total / len(costs)


def decide(held: Paired, unseen: Paired, rules: GateRules) -> tuple[str, list[str]]:
    reasons, ok = [], True
    if held.gain < rules.min_gain:
        ok = False
        reasons.append(f"held-out gain {held.gain:+.1%} is under the required {rules.min_gain:.0%}")
    else:
        reasons.append(f"held-out gain {held.gain:+.1%} meets the required {rules.min_gain:.0%}")
    if held.p_value >= rules.alpha:
        ok = False
        reasons.append(f"McNemar p = {held.p_value:.3g} on {held.b + held.c} disagreements is not under {rules.alpha}")
    elif held.gain < 0:
        # significant, but the wrong way round: the trained model lost more of the disagreements
        reasons.append(f"McNemar p = {held.p_value:.3g} on {held.b + held.c} disagreements, "
                       f"but the trained model lost more of them ({held.c} to {held.b})")
    else:
        reasons.append(f"McNemar p = {held.p_value:.3g} on {held.b + held.c} disagreements")
    if unseen.gain < -rules.unseen_margin:
        ok = False
        reasons.append(f"never-trained families dropped by {-unseen.gain:.1%}, past the {rules.unseen_margin:.0%} limit")
    else:
        reasons.append(f"never-trained families changed {unseen.gain:+.1%}, within the {rules.unseen_margin:.0%} limit")
    return ("promote" if ok else "reject"), reasons


def run_gate(conn, incumbent, candidate, heldout, unseen, gold_cache, teacher_cost: float | None,
             rules: GateRules | None = None) -> GateReport:
    rules = rules or GateRules()
    ih, ihc, irows = score(conn, incumbent, heldout, gold_cache)
    ch, chc, crows = score(conn, candidate, heldout, gold_cache)
    iu, iuc, iunseen = score(conn, incumbent, unseen, gold_cache)
    cu, cuc, cunseen = score(conn, candidate, unseen, gold_cache)
    held, uns = pair(ih, ch), pair(iu, cu)
    decision, reasons = decide(held, uns, rules)
    per_case = [{"case": a["case"], "family": a["family"], "incumbent": a["passed"], "candidate": b["passed"]}
                for a, b in zip(irows, crows)]
    per_family = _family_breakdown(irows, crows, unseen=False) + _family_breakdown(iunseen, cunseen, unseen=True)
    mode = "sim" if "sim" in (incumbent.mode, candidate.mode) else "live"
    return GateReport(incumbent.name, candidate.name, held, uns,
                      _cascade_cost(ih + iu, ihc + iuc, teacher_cost),
                      _cascade_cost(ch + cu, chc + cuc, teacher_cost),
                      decision, reasons, mode, per_case, per_family)
