"""The gate: a new model goes live only if it beats the current one on cases
it never trained on.

Both models answer the same held-out cases, so the comparison is paired and
the right test is McNemar's exact test on the cases where they disagree. The
gate also checks two families that never appear in training, so a model that
learned the training cases by heart and got worse elsewhere is stopped.

Each retrain spends a fixed slice of alpha (alpha / max_looks). A later
retrain is judged on a fresh held-out vintage; the original set stays as a
second vintage and is reported beside it. No family large enough to judge
may drop past the per-family floor, even when overall McNemar looks good.

Scoring stays in Molt (SQL checks, costs, the report the app already shows).
The paired decision is delegated to provegate. Provegate 0.3.0 is not on
main yet: API or inference errors, a minimum family size, an error-rate
refusal, and readable p-values are applied here so the later swap is a
small follow-up.

TODO: switch the git dependency to the PyPI package `provegate>=0.3.0`
once that release is published, and pass errored outcomes, min_family_n,
and max_error_rate through provegate's GateRules instead of the wrappers
below.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from provegate.gate import decide as provegate_decide
from provegate.gate import pair as provegate_pair
from provegate.types import FamilyStats, GateRules as ProveGateRules
from provegate.types import PairedStats

from . import agent, diagnose, verifier
from .stats import format_p, mcnemar_exact, wilson

# Keep these aligned with provegate.types.GateRules on main (0.2.1).
FAMILY_MAX_DROP = 0.25
MIN_FAMILY_N = 5
MAX_ERROR_RATE = 0.05


@dataclass
class GateRules:
    alpha: float = 0.05          # total McNemar budget across retrains
    min_gain: float = 0.03       # absolute pass-rate gain needed on the held-out set
    unseen_margin: float = 0.05  # largest drop allowed on never-trained families
    family_max_drop: float = FAMILY_MAX_DROP  # aligned with provegate family_margin
    max_looks: int = 4           # retrains that share the alpha budget
    vintage_margin: float = 0.05  # largest drop allowed on the previous holdout vintage
    min_family_n: int = MIN_FAMILY_N  # families smaller than this cannot veto
    max_error_rate: float = MAX_ERROR_RATE  # refuse promote/reject above this error share

    def look_alpha(self) -> float:
        """Fixed per-retrain budget, e.g. 0.05 / 4 = 0.0125."""
        looks = max(1, int(self.max_looks))
        return self.alpha / looks

    def provegate_rules(self) -> ProveGateRules:
        """Rules for one look. Alpha is the per-retrain budget Molt already uses."""
        return ProveGateRules(
            alpha=self.look_alpha(),
            min_gain=self.min_gain,
            unseen_margin=self.unseen_margin,
            family_margin=self.family_max_drop,
            max_looks=self.max_looks,
        )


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
    n_errored: int = 0
    n_attempted: int = 0

    @property
    def gain(self) -> float:
        return self.candidate_rate - self.incumbent_rate

    @property
    def p_display(self) -> str:
        return format_p(self.p_value)


def _from_provegate(stats: PairedStats, *, n_errored: int = 0, n_attempted: int = 0) -> Paired:
    return Paired(
        stats.n, stats.current_pass, stats.candidate_pass, stats.wins, stats.losses,
        stats.p_value, stats.current_rate, stats.candidate_rate,
        stats.current_ci, stats.candidate_ci, n_errored, n_attempted or stats.n,
    )


def pair(inc: list[bool], cand: list[bool], *, n_errored: int = 0, n_attempted: int = 0) -> Paired:
    assert len(inc) == len(cand)
    stats = provegate_pair(inc, cand)
    # Keep Molt's exact McNemar implementation as a cross-check; values match.
    p = mcnemar_exact(stats.wins, stats.losses)
    paired = _from_provegate(stats, n_errored=n_errored, n_attempted=n_attempted or stats.n)
    paired.p_value = p
    if stats.n:
        paired.incumbent_ci = wilson(stats.current_pass, stats.n)
        paired.candidate_ci = wilson(stats.candidate_pass, stats.n)
    return paired


def _to_paired_stats(p: Paired) -> PairedStats:
    gain = p.candidate_pass - p.incumbent_pass
    return PairedStats(
        n=p.n,
        current_pass=p.incumbent_pass,
        candidate_pass=p.candidate_pass,
        wins=p.b,
        losses=p.c,
        p_value=p.p_value,
        p_exact=format_p(p.p_value),
        current_rate=p.incumbent_rate,
        candidate_rate=p.candidate_rate,
        gain=p.gain,
        gain_exact=f"{gain}/{p.n}" if p.n else "0/0",
        current_ci=p.incumbent_ci,
        candidate_ci=p.candidate_ci,
    )


@dataclass
class GateReport:
    incumbent: str
    candidate: str
    heldout: Paired
    unseen: Paired
    incumbent_cost_per_task: float | None   # cascade cost: model + big-model fallback when it fails
    candidate_cost_per_task: float | None
    decision: str                            # promote | reject | inconclusive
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
    errors: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["heldout"]["gain"] = self.heldout.gain
        d["heldout"]["p_display"] = self.heldout.p_display
        d["unseen"]["gain"] = self.unseen.gain
        d["unseen"]["p_display"] = self.unseen.p_display
        if self.legacy_heldout is not None:
            d["legacy_heldout"]["gain"] = self.legacy_heldout.gain
            d["legacy_heldout"]["p_display"] = self.legacy_heldout.p_display
        return d


def _workers() -> int:
    return max(1, int(os.environ.get("MOLT_WORKERS", "4")))


def _short_rows(rows) -> list | None:
    if not rows:
        return None
    return [list(r) if isinstance(r, tuple) else r for r in rows[:8]]


def _outcome(reason: str | None, passed: bool) -> str:
    if reason == "model_error":
        return "errored"
    return "pass" if passed else "fail"


def score(conn, model, cases, gold_cache) -> tuple[list[bool], list[float | None], list[dict]]:
    """Ask the model every case (calls run in parallel), then check each answer.

    Checks run one at a time on the shared database connection. Each row
    records why a question failed: wrong rows, SQL that never ran, or an
    API / inference error. Errors are an `errored` outcome, not a wrong answer.
    """
    passes, costs, rows = [], [], []
    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        attempts = list(pool.map(lambda c: agent.attempt(model, c.question), cases))
    for case, a in zip(cases, attempts):
        v = agent.check(conn, a, gold_rows=gold_cache[case.id], ordered=case.ordered)
        outcome = _outcome(v.reason, v.passed)
        passes.append(v.passed)
        costs.append(a.cost)
        rows.append({
            "case": case.id, "family": case.family, "passed": v.passed, "reason": v.reason,
            "outcome": outcome, "errored": outcome == "errored",
            "kind": diagnose.failure_kind(v.reason, v.passed), "sql": a.sql,
            "rows": _short_rows(v.rows), "error": v.error,
        })
    return passes, costs, rows


def _scored_pairs(irows: list[dict], crows: list[dict]) -> tuple[list[bool], list[bool], int]:
    """Drop pairs where either side errored. Those cases are not wrong answers."""
    inc, cand, errored = [], [], 0
    for a, b in zip(irows, crows):
        if a.get("errored") or b.get("errored") or a.get("outcome") == "errored" or b.get("outcome") == "errored":
            errored += 1
            continue
        inc.append(bool(a["passed"]))
        cand.append(bool(b["passed"]))
    return inc, cand, errored


def _error_rate(n_errored: int, n_attempted: int) -> float:
    return (n_errored / n_attempted) if n_attempted else 0.0


def _family_breakdown(irows: list[dict], crows: list[dict], *, unseen: bool, vintage: int | None = None) -> list[dict]:
    grouped: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for a, b in zip(irows, crows):
        grouped[a["family"]].append((a, b))
    out = []
    for fam, pairs in grouped.items():
        scored = [(i, c) for i, c in pairs
                  if not i.get("errored") and not c.get("errored")
                  and i.get("outcome") != "errored" and c.get("outcome") != "errored"]
        n = len(scored)
        n_errored = len(pairs) - n
        ip = sum(1 for i, _ in scored if i["passed"])
        cp = sum(1 for _, c in scored if c["passed"])
        b_cnt = sum(1 for i, c in scored if c["passed"] and not i["passed"])
        c_cnt = sum(1 for i, c in scored if i["passed"] and not c["passed"])
        ir = ip / n if n else 0.0
        cr = cp / n if n else 0.0
        cand_wrong = sum(1 for _, c in pairs if c.get("kind") == "wrong_rows")
        cand_exec = sum(1 for _, c in pairs if c.get("kind") == "execution_failure")
        cand_err = sum(1 for _, c in pairs if c.get("kind") == "errored" or c.get("errored"))
        row = {
            "family": fam,
            "split": "unseen" if unseen else "heldout",
            "unseen": unseen,
            "n": n,
            "n_attempted": len(pairs),
            "n_errored": n_errored,
            "incumbent_pass": ip,
            "candidate_pass": cp,
            "incumbent_rate": ir,
            "candidate_rate": cr,
            "delta": cr - ir,
            "b": b_cnt,
            "c": c_cnt,
            "candidate_wrong_rows": cand_wrong,
            "candidate_execution_failure": cand_exec,
            "candidate_errored": cand_err,
        }
        if vintage is not None:
            row["vintage"] = vintage
        out.append(row)
    out.sort(key=lambda r: (-r["delta"], r["family"]))
    return out


def _cascade_cost(rows, costs, teacher_cost):
    scored = [(r, c) for r, c in zip(rows, costs) if not r.get("errored") and r.get("outcome") != "errored"]
    if teacher_cost is None or not scored or any(c is None for _, c in scored):
        return None
    total = sum(c + (0 if r["passed"] else teacher_cost) for r, c in scored)
    return total / len(scored)


def _pair_cases(irows: list[dict], crows: list[dict], *, split: str, vintage: int) -> list[dict]:
    out = []
    for a, b in zip(irows, crows):
        out.append({
            "case": a["case"], "family": a["family"], "split": split, "vintage": vintage,
            "incumbent": a["passed"], "candidate": b["passed"],
            "incumbent_outcome": a.get("outcome") or ("pass" if a["passed"] else "fail"),
            "candidate_outcome": b.get("outcome") or ("pass" if b["passed"] else "fail"),
            "incumbent_reason": a["reason"], "candidate_reason": b["reason"],
            "incumbent_kind": a["kind"], "candidate_kind": b["kind"],
            "incumbent_sql": a.get("sql"), "candidate_sql": b.get("sql"),
            "incumbent_rows": a.get("rows"), "candidate_rows": b.get("rows"),
            "incumbent_error": a.get("error"), "candidate_error": b.get("error"),
        })
    return out


def _family_stats(per_family: list[dict], *, min_family_n: int) -> list[FamilyStats]:
    """Families large enough for the floor. Smaller families stay in the report."""
    rows = []
    for fam in per_family:
        if fam.get("split") == "legacy":
            continue
        n = int(fam.get("n") or 0)
        if n < min_family_n:
            continue
        current_rate = float(fam["incumbent_rate"])
        candidate_rate = float(fam["candidate_rate"])
        rows.append(FamilyStats(
            family=fam["family"],
            split="unseen" if fam.get("unseen") or fam.get("split") == "unseen" else "heldout",
            n=n,
            current_pass=int(fam["incumbent_pass"]),
            candidate_pass=int(fam["candidate_pass"]),
            wins=int(fam.get("b") or 0),
            losses=int(fam.get("c") or 0),
            current_rate=current_rate,
            candidate_rate=candidate_rate,
            delta=float(fam["delta"]) if "delta" in fam else candidate_rate - current_rate,
            delta_exact=f"{int(fam['candidate_pass']) - int(fam['incumbent_pass'])}/{n}",
        ))
    return rows


def _readable_reasons(reasons: list[str], held: Paired) -> list[str]:
    """Keep provegate's exact counts, and show a readable McNemar p-value."""
    out = []
    p_text = format_p(held.p_value)
    for reason in reasons:
        if "McNemar" in reason:
            # Replace the raw float / fraction dump with a readable p-value,
            # and keep Molt's disagreement wording the tests and UI already use.
            extra = ""
            if "lost more" in reason:
                extra = f", but the trained model lost more of them ({held.c} to {held.b})"
            elif "is not under" in reason:
                extra = " is not under the per-retrain budget"
            out.append(f"McNemar p = {p_text} on {held.b + held.c} disagreements{extra}")
        else:
            out.append(reason)
    return out


def decide(held: Paired, unseen: Paired, rules: GateRules, *,
           per_family: list[dict] | None = None,
           legacy: Paired | None = None,
           looks_used: int = 1,
           error_rate: float = 0.0,
           n_errored: int = 0,
           n_attempted: int = 0) -> tuple[str, list[str]]:
    if n_attempted and error_rate > rules.max_error_rate:
        return "inconclusive", [
            f"{n_errored}/{n_attempted} exam cases errored ({error_rate:.1%}), "
            f"past the {rules.max_error_rate:.0%} error limit, so the gate will not promote or reject"
        ]
    if held.n == 0:
        return "inconclusive", ["no scored held-out cases remain after dropping errors"]

    budget_exhausted = looks_used > rules.max_looks
    family_rows = _family_stats(per_family or [], min_family_n=rules.min_family_n) if per_family else None
    label, reasons = provegate_decide(
        _to_paired_stats(held),
        _to_paired_stats(unseen) if unseen.n else None,
        rules.provegate_rules(),
        per_family=family_rows,
        budget_exhausted=budget_exhausted,
        attempt=looks_used,
    )
    reasons = _readable_reasons(reasons, held)
    if unseen.n and unseen.gain < -rules.unseen_margin:
        reasons.append(
            f"never-trained families dropped by {-unseen.gain:.1%}, past the {rules.unseen_margin:.0%} limit"
        )
    if per_family:
        skipped = [f["family"] for f in per_family
                   if f.get("split") != "legacy" and 0 < int(f.get("n") or 0) < rules.min_family_n]
        if skipped:
            reasons.append(
                f"families smaller than {rules.min_family_n} cases were reported but "
                f"could not veto: {', '.join(skipped)}"
            )
    if legacy is not None and legacy.n and legacy is not held:
        if legacy.gain < -rules.vintage_margin:
            label = "REJECT"
            reasons.append(
                f"previous holdout vintage dropped by {-legacy.gain:.1%}, past the "
                f"{rules.vintage_margin:.0%} limit (fresh set alone is not enough)"
            )
        else:
            reasons.append(
                f"previous holdout vintage changed {legacy.gain:+.1%}, within the "
                f"{rules.vintage_margin:.0%} limit"
            )
    mapped = {"PROMOTE": "promote", "REJECT": "reject", "INCONCLUSIVE": "inconclusive"}
    return mapped.get(label, label.lower()), reasons


def run_gate(conn, incumbent, candidate, heldout, unseen, gold_cache, teacher_cost: float | None,
             rules: GateRules | None = None, *, legacy_heldout=None, vintage: int = 0,
             looks_used: int = 1) -> GateReport:
    rules = rules or GateRules()
    _, ihc, irows = score(conn, incumbent, heldout, gold_cache)
    _, chc, crows = score(conn, candidate, heldout, gold_cache)
    _, iuc, iunseen = score(conn, incumbent, unseen, gold_cache)
    _, cuc, cunseen = score(conn, candidate, unseen, gold_cache)
    ih, ch, held_err = _scored_pairs(irows, crows)
    iu, cu, unseen_err = _scored_pairs(iunseen, cunseen)
    held = pair(ih, ch, n_errored=held_err, n_attempted=len(heldout))
    uns = pair(iu, cu, n_errored=unseen_err, n_attempted=len(unseen))

    legacy_pair = None
    legacy_cases = []
    legacy_irows = legacy_crows = None
    same_legacy = (
        legacy_heldout is None
        or [c.id for c in legacy_heldout] == [c.id for c in heldout]
    )
    legacy_err = 0
    if not same_legacy:
        _, _, legacy_irows = score(conn, incumbent, legacy_heldout, gold_cache)
        _, _, legacy_crows = score(conn, candidate, legacy_heldout, gold_cache)
        il, cl, legacy_err = _scored_pairs(legacy_irows, legacy_crows)
        legacy_pair = pair(il, cl, n_errored=legacy_err, n_attempted=len(legacy_heldout))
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

    n_attempted = len(heldout) + len(unseen) + (0 if same_legacy else len(legacy_heldout))
    n_errored = held_err + unseen_err + legacy_err
    error_rate = _error_rate(n_errored, n_attempted)
    errors = {
        "n_errored": n_errored,
        "n_attempted": n_attempted,
        "error_rate": error_rate,
        "max_error_rate": rules.max_error_rate,
        "heldout_errored": held_err,
        "unseen_errored": unseen_err,
        "legacy_errored": legacy_err,
    }

    decision, reasons = decide(
        held, uns, rules, per_family=per_family, legacy=legacy_pair,
        looks_used=looks_used, error_rate=error_rate, n_errored=n_errored,
        n_attempted=n_attempted,
    )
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
        "errors": errors,
    }
    return GateReport(
        incumbent.name, candidate.name, held, uns,
        _cascade_cost(irows + iunseen, ihc + iuc, teacher_cost),
        _cascade_cost(crows + cunseen, chc + cuc, teacher_cost),
        decision, reasons, mode, per_case, per_family, failure, diagnostics,
        None if same_legacy else legacy_pair, vintage, 0, rules.look_alpha(), looks_used, exam,
        errors,
    )
