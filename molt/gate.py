"""The gate: a new model goes live only if it beats the current one on cases
it never trained on.

Molt still scores the SQL exam, costs, and the report the app already shows.
The paired decision, errored-case handling, minimum family size, family floor,
readable p-values, and never-trained check come from provegate 0.3.1.

The dependency is pinned to provegate 0.3.1 on `main` at commit
`556fd9b2f50aa05dc7cc5454d07a10a1b89e8716`.
TODO: switch to the PyPI package `provegate>=0.3.1` once that release is published.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from provegate import check as provegate_check
from provegate.gate import decide as provegate_decide
from provegate.gate import pair as provegate_pair
from provegate.types import CaseResult, FamilyStats, GateRules as ProveGateRules
from provegate.types import PairedStats

from . import agent, diagnose, verifier, workload
from .stats import format_p

# Defaults match provegate 0.3.1 / Molt's original live gate.
FAMILY_MAX_DROP = 0.20
MIN_FAMILY_N = 5
MAX_ERROR_RATE = 0.05


@dataclass
class GateRules:
    alpha: float = 0.05
    min_gain: float = 0.03
    unseen_margin: float = 0.05
    family_max_drop: float = FAMILY_MAX_DROP
    max_looks: int = 4
    vintage_margin: float = 0.05  # Molt still reports a previous-vintage drop beside the fresh exam
    min_family_n: int = MIN_FAMILY_N
    max_error_rate: float = MAX_ERROR_RATE
    unseen_noise_cases: int = 3

    def look_alpha(self) -> float:
        looks = max(1, int(self.max_looks))
        return self.alpha / looks

    def provegate_rules(self) -> ProveGateRules:
        return ProveGateRules(
            alpha=self.alpha,
            min_gain=self.min_gain,
            unseen_margin=self.unseen_margin,
            family_margin=self.family_max_drop,
            max_looks=self.max_looks,
            min_family_size=self.min_family_n,
            unseen_noise_cases=self.unseen_noise_cases,
            max_error_rate=self.max_error_rate,
        )


@dataclass
class Paired:
    n: int
    incumbent_pass: int
    candidate_pass: int
    b: int
    c: int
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


def _from_provegate(stats: PairedStats, *, n_attempted: int = 0) -> Paired:
    return Paired(
        stats.n, stats.current_pass, stats.candidate_pass, stats.wins, stats.losses,
        stats.p_value, stats.current_rate, stats.candidate_rate,
        stats.current_ci, stats.candidate_ci, stats.errored, n_attempted or (stats.n + stats.errored),
    )


def pair(inc: list[bool], cand: list[bool], *, n_errored: int = 0, n_attempted: int = 0) -> Paired:
    assert len(inc) == len(cand)
    return _from_provegate(provegate_pair(inc, cand, errored=n_errored), n_attempted=n_attempted)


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
        errored=p.n_errored,
    )


@dataclass
class GateReport:
    incumbent: str
    candidate: str
    heldout: Paired
    unseen: Paired
    incumbent_cost_per_task: float | None
    candidate_cost_per_task: float | None
    decision: str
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
    """Ask the model every case, then check each answer.

    An API or inference error is an `errored` outcome. SQL that never ran is
    still a scored failure: the model produced that answer.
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


def _cases_from_rows(irows: list[dict], crows: list[dict], *, split: str) -> list[CaseResult]:
    """Build provegate cases. Only infrastructure / API errors are marked errored.

    SQL that never ran (`sql_error`, `timeout`, `no_sql`, `unsafe`) stays a
    scored failure. Provegate 0.3.1 uses the same rule, and the explicit
    errored flags keep that mapping even if a later parser reads the reasons.
    """
    out = []
    for a, b in zip(irows, crows):
        out.append(CaseResult(
            case_id=a["case"],
            family=a["family"],
            current_passed=bool(a["passed"]) and not a.get("errored"),
            candidate_passed=bool(b["passed"]) and not b.get("errored"),
            split=split,
            current_reason=a.get("reason"),
            candidate_reason=b.get("reason"),
            current_errored=bool(a.get("errored")),
            candidate_errored=bool(b.get("errored")),
            current_answer=a.get("sql"),
            candidate_answer=b.get("sql"),
        ))
    return out


def _family_reason_counts(irows: list[dict], crows: list[dict]) -> dict[str, dict]:
    counts: dict[str, dict] = {}
    for a, b in zip(irows, crows):
        slot = counts.setdefault(a["family"], {
            "candidate_wrong_rows": 0, "candidate_execution_failure": 0, "candidate_errored": 0,
        })
        if b.get("kind") == "wrong_rows":
            slot["candidate_wrong_rows"] += 1
        elif b.get("kind") == "execution_failure":
            slot["candidate_execution_failure"] += 1
        elif b.get("kind") == "errored" or b.get("errored"):
            slot["candidate_errored"] += 1
    return counts


def _family_rows(per_family, extras: dict[str, dict] | None = None) -> list[dict]:
    rows = []
    extras = extras or {}
    for fam in per_family:
        row = fam.to_dict() if hasattr(fam, "to_dict") else dict(fam)
        unseen = row.get("split") == "unseen"
        extra = extras.get(row["family"], {})
        rows.append({
            "family": row["family"],
            "split": row.get("split") or ("unseen" if unseen else "heldout"),
            "unseen": unseen,
            "n": row["n"],
            "n_errored": row.get("errored", 0),
            "incumbent_pass": row.get("current_pass", row.get("incumbent_pass")),
            "candidate_pass": row["candidate_pass"],
            "incumbent_rate": row.get("current_rate", row.get("incumbent_rate")),
            "candidate_rate": row["candidate_rate"],
            "delta": row["delta"],
            "b": row.get("wins", row.get("b", 0)),
            "c": row.get("losses", row.get("c", 0)),
            "candidate_wrong_rows": extra.get("candidate_wrong_rows", 0),
            "candidate_execution_failure": extra.get("candidate_execution_failure", 0),
            "candidate_errored": extra.get("candidate_errored", row.get("errored", 0)),
        })
    return rows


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


def _cascade_cost(rows, costs, teacher_cost):
    scored = [(r, c) for r, c in zip(rows, costs) if not r.get("errored")]
    if teacher_cost is None or not scored or any(c is None for _, c in scored):
        return None
    total = sum(c + (0 if r["passed"] else teacher_cost) for r, c in scored)
    return total / len(scored)


def _family_stats(per_family: list[dict]) -> list[FamilyStats]:
    rows = []
    for fam in per_family:
        if fam.get("split") == "legacy":
            continue
        n = int(fam.get("n") or 0)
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
            delta_exact=f"{int(fam['candidate_pass']) - int(fam['incumbent_pass'])}/{n}" if n else "0/0",
            errored=int(fam.get("n_errored") or 0),
        ))
    return rows


def decide(held: Paired, unseen: Paired, rules: GateRules, *,
           per_family: list[dict] | None = None,
           legacy: Paired | None = None,
           looks_used: int = 1,
           error_rate: float = 0.0,
           n_errored: int = 0,
           n_attempted: int = 0) -> tuple[str, list[str]]:
    pg_rules = rules.provegate_rules()
    look_alpha = rules.look_alpha()
    decided_rules = ProveGateRules(
        alpha=look_alpha,
        min_gain=pg_rules.min_gain,
        unseen_margin=pg_rules.unseen_margin,
        family_margin=pg_rules.family_margin,
        max_looks=pg_rules.max_looks,
        min_family_size=pg_rules.min_family_size,
        unseen_noise_cases=pg_rules.unseen_noise_cases,
        max_error_rate=pg_rules.max_error_rate,
    )
    family_rows = _family_stats(per_family) if per_family else None
    label, reasons = provegate_decide(
        _to_paired_stats(held),
        _to_paired_stats(unseen) if unseen.n or unseen.n_errored else None,
        decided_rules,
        per_family=family_rows,
        budget_exhausted=looks_used > rules.max_looks,
        attempt=looks_used,
        n_cases=n_attempted or (held.n + unseen.n + n_errored),
        n_errored=n_errored,
    )
    # An error refusal is inconclusive. A later vintage drop must not turn
    # that refusal into a REJECT.
    if label != "INCONCLUSIVE" and legacy is not None and legacy.n and legacy is not held:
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
    elif label == "INCONCLUSIVE" and legacy is not None and legacy.n and legacy is not held:
        reasons.append(
            f"previous holdout vintage changed {legacy.gain:+.1%}; "
            "the fresh exam was already inconclusive, so that drop does not reject"
        )
    mapped = {"PROMOTE": "promote", "REJECT": "reject", "INCONCLUSIVE": "inconclusive"}
    return mapped.get(label, str(label).lower()), reasons


def _unique_error_counts(*row_pairs: tuple[list[dict], list[dict]]) -> tuple[int, int]:
    """Count each scored row once, even when a later look reuses the unseen split."""
    n_errored = 0
    n_attempted = 0
    for irows, crows in row_pairs:
        for a, b in zip(irows, crows):
            n_attempted += 1
            if a.get("errored") or b.get("errored"):
                n_errored += 1
    return n_errored, n_attempted


def _errors_from_counts(n_errored: int, n_attempted: int, rules: GateRules) -> dict:
    return {
        "n_errored": n_errored,
        "n_attempted": n_attempted,
        "error_rate": (n_errored / n_attempted) if n_attempted else 0.0,
        "max_error_rate": rules.max_error_rate,
    }


def _combine_dual(fresh, vintage) -> tuple[str, list[str]]:
    """Same combination rule as provegate.check_vintages, with both reason lists kept."""
    reasons = [
        f"fresh exam {fresh.exam_id or 'fresh'}: {fresh.decision} "
        f"({fresh.heldout.candidate_pass}/{fresh.heldout.n} vs "
        f"{fresh.heldout.current_pass}/{fresh.heldout.n})",
        f"second-vintage holdout {vintage.exam_id or 'vintage'}: {vintage.decision} "
        f"({vintage.heldout.candidate_pass}/{vintage.heldout.n} vs "
        f"{vintage.heldout.current_pass}/{vintage.heldout.n})",
    ]
    if fresh.decision == "PROMOTE" and vintage.decision == "REJECT":
        label = "REJECT"
        reasons.append(
            "fresh exam promoted the candidate but the second-vintage holdout "
            "rejected it, which is overfit to the rotation"
        )
    elif fresh.decision == "REJECT" or vintage.decision == "REJECT":
        label = "REJECT"
        reasons.append("at least one holdout rejected the candidate")
    elif fresh.decision == "PROMOTE" and vintage.decision != "REJECT":
        label = "PROMOTE"
        reasons.append(
            "fresh exam promoted the candidate and the second-vintage holdout "
            f"did not reject it ({vintage.decision})"
        )
    else:
        label = "INCONCLUSIVE"
        reasons.append(
            f"fresh exam was {fresh.decision} and the second-vintage "
            f"holdout was {vintage.decision}"
        )
    reasons.extend(fresh.reasons)
    reasons.extend(vintage.reasons)
    return label, reasons


def run_gate(conn, incumbent, candidate, heldout, unseen, gold_cache, teacher_cost: float | None,
             rules: GateRules | None = None, *, legacy_heldout=None, vintage: int = 0,
             looks_used: int = 1) -> GateReport:
    rules = rules or GateRules()
    _, ihc, irows = score(conn, incumbent, heldout, gold_cache)
    _, chc, crows = score(conn, candidate, heldout, gold_cache)
    _, iuc, iunseen = score(conn, incumbent, unseen, gold_cache)
    _, cuc, cunseen = score(conn, candidate, unseen, gold_cache)

    fresh_cases = (
        _cases_from_rows(irows, crows, split="heldout")
        + _cases_from_rows(iunseen, cunseen, split="unseen")
    )
    never_trained = sorted(workload.UNSEEN_FAMILIES)
    pg_rules = rules.provegate_rules()

    same_legacy = (
        legacy_heldout is None
        or [c.id for c in legacy_heldout] == [c.id for c in heldout]
    )
    legacy_irows = legacy_crows = None
    legacy_cases_pg = None
    if not same_legacy:
        _, _, legacy_irows = score(conn, incumbent, legacy_heldout, gold_cache)
        _, _, legacy_crows = score(conn, candidate, legacy_heldout, gold_cache)
        # Never-trained rows belong to the fresh exam only. Putting them on
        # the vintage exam as well would count the same errors twice.
        legacy_cases_pg = _cases_from_rows(legacy_irows, legacy_crows, split="heldout")
        decision = provegate_check(
            fresh_cases,
            rules=pg_rules,
            never_trained_families=never_trained,
            current_name=incumbent.name,
            candidate_name=candidate.name,
            attempt=looks_used,
            exam_id=f"vintage-{vintage}",
        )
        legacy_decision = provegate_check(
            legacy_cases_pg,
            rules=pg_rules,
            current_name=incumbent.name,
            candidate_name=candidate.name,
            attempt=looks_used,
            exam_id="vintage-0",
        )
        label, reasons = _combine_dual(decision, legacy_decision)
    else:
        decision = provegate_check(
            fresh_cases,
            rules=pg_rules,
            never_trained_families=never_trained,
            current_name=incumbent.name,
            candidate_name=candidate.name,
            attempt=looks_used,
            exam_id=f"vintage-{vintage}",
        )
        label = decision.decision
        reasons = list(decision.reasons)
        legacy_decision = None

    held = _from_provegate(decision.heldout, n_attempted=len(heldout))
    uns = _from_provegate(decision.unseen, n_attempted=len(unseen)) if decision.unseen else pair([], [])
    legacy_pair = None if same_legacy else _from_provegate(legacy_decision.heldout, n_attempted=len(legacy_heldout))

    per_case = (
        _pair_cases(irows, crows, split="heldout", vintage=vintage)
        + _pair_cases(iunseen, cunseen, split="unseen", vintage=vintage)
    )
    if not same_legacy:
        per_case += _pair_cases(legacy_irows, legacy_crows, split="legacy", vintage=0)

    extras = _family_reason_counts(irows + iunseen, crows + cunseen)
    per_family = _family_rows(decision.per_family, extras)
    if not same_legacy:
        legacy_extras = _family_reason_counts(legacy_irows, legacy_crows)
        for row in _family_rows(legacy_decision.per_family, legacy_extras):
            if row["split"] != "unseen":
                row["split"] = "legacy"
                per_family.append(row)

    row_pairs = [(irows, crows), (iunseen, cunseen)]
    if not same_legacy:
        row_pairs.append((legacy_irows, legacy_crows))
    n_errored, n_attempted = _unique_error_counts(*row_pairs)
    errors = _errors_from_counts(n_errored, n_attempted, rules)
    exam_refused = any(
        "will not decide" in r
        for r in (list(decision.reasons) + (list(legacy_decision.reasons) if legacy_decision else []))
    )
    if errors["error_rate"] > rules.max_error_rate or exam_refused:
        label = "INCONCLUSIVE"
        refusal = (
            f"errored share {n_errored}/{n_attempted} is above the "
            f"{rules.max_error_rate:.0%} limit, so the gate will not decide"
            if errors["error_rate"] > rules.max_error_rate
            else "an exam refused to decide because too many cases errored"
        )
        if refusal not in reasons:
            reasons.append(refusal)

    diagnostics = diagnose.diagnose_report(
        [r for r in per_case if r["split"] != "legacy"],
        [f for f in per_family if f.get("split") != "legacy"],
        uns,
    )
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
    mapped = {"PROMOTE": "promote", "REJECT": "reject", "INCONCLUSIVE": "inconclusive"}
    return GateReport(
        incumbent.name, candidate.name, held, uns,
        _cascade_cost(irows + iunseen, ihc + iuc, teacher_cost),
        _cascade_cost(crows + cunseen, chc + cuc, teacher_cost),
        mapped.get(label, str(label).lower()), reasons, mode, per_case, per_family, failure, diagnostics,
        legacy_pair, vintage, 0, decision.alpha_used or rules.look_alpha(), looks_used, exam,
        errors,
    )
