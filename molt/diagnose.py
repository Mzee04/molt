"""Diagnostics for a gate run.

The gate itself stays a comparator: it promotes or rejects from paired
outcomes. These helpers explain a rejection after the fact. They split
failures into wrong rows versus SQL that never ran, flag a never-trained
drop past the gate's noise-aware limit as a failed control condition, and
ask whether a collapsed family is returning the same wrong answer every
time (an inverted policy) or scattering errors (forgetting).
"""

from __future__ import annotations

from collections import Counter

WRONG_ROW_REASONS = frozenset({"wrong_result", "mismatch"})
EXECUTION_REASONS = frozenset({
    "no_sql", "unsafe", "sql_error", "timeout", "empty",
})
ERROR_REASONS = frozenset({"model_error", "errored"})

# A family is treated as collapsed when the candidate keeps at most this
# share of the incumbent's right answers, and the incumbent had several.
COLLAPSE_KEEP = 0.25
COLLAPSE_MIN_INCUMBENT = 4
# Same-wrong-answer: this share of the candidate's failures must agree.
SAME_ANSWER_SHARE = 0.8


def failure_kind(reason: str | None, passed: bool = False) -> str:
    """ok | wrong_rows | execution_failure | errored."""
    if passed or reason == "ok":
        return "ok"
    if reason in ERROR_REASONS:
        return "errored"
    if reason in WRONG_ROW_REASONS:
        return "wrong_rows"
    return "execution_failure"


def _answer_key(row: dict, side: str) -> str:
    """Stable fingerprint of one model's answer: rows if the query ran, else the reason."""
    kind = row.get(f"{side}_kind") or failure_kind(row.get(f"{side}_reason"), bool(row.get(side)))
    if kind == "ok":
        return "ok"
    rows = row.get(f"{side}_rows")
    if rows:
        return "rows:" + repr(rows)
    sql = row.get(f"{side}_sql")
    reason = row.get(f"{side}_reason") or "unknown"
    if sql:
        return f"{reason}:{sql.strip()}"
    return f"{reason}:"


def failure_summary(per_case: list[dict], *, side: str = "candidate") -> dict:
    """Count why `side` failed, overall and per family."""
    totals = {"ok": 0, "wrong_rows": 0, "execution_failure": 0, "errored": 0}
    by_family: dict[str, dict] = {}
    by_reason: Counter = Counter()
    for row in per_case:
        kind = row.get(f"{side}_kind") or failure_kind(row.get(f"{side}_reason"), bool(row.get(side)))
        totals[kind] = totals.get(kind, 0) + 1
        reason = row.get(f"{side}_reason") or ("ok" if row.get(side) else "unknown")
        if kind != "ok":
            by_reason[reason] += 1
        fam = row.get("family") or "unknown"
        slot = by_family.setdefault(
            fam, {"n": 0, "ok": 0, "wrong_rows": 0, "execution_failure": 0, "errored": 0, "reasons": {}})
        slot["n"] += 1
        slot[kind] = slot.get(kind, 0) + 1
        if kind != "ok":
            slot["reasons"][reason] = slot["reasons"].get(reason, 0) + 1
    return {
        "side": side,
        "n": len(per_case),
        "ok": totals["ok"],
        "wrong_rows": totals["wrong_rows"],
        "execution_failure": totals["execution_failure"],
        "errored": totals["errored"],
        "reasons": dict(by_reason),
        "by_family": by_family,
    }


def collapsed_families(per_family: list[dict]) -> list[dict]:
    out = []
    for fam in per_family:
        ip, cp, n = fam.get("incumbent_pass", 0), fam.get("candidate_pass", 0), fam.get("n", 0)
        if ip < COLLAPSE_MIN_INCUMBENT:
            continue
        if cp <= ip * COLLAPSE_KEEP:
            out.append({**fam, "kept_share": (cp / ip) if ip else 0.0, "n": n})
    return out


def same_wrong_answer(per_case: list[dict], family: str) -> dict:
    """Did the candidate fail this family with one repeated wrong answer?"""
    rows = [r for r in per_case if r.get("family") == family]
    fails = [r for r in rows if not r.get("candidate")]
    inc_fails = [r for r in rows if not r.get("incumbent")]
    cand_keys = [_answer_key(r, "candidate") for r in fails]
    inc_keys = [_answer_key(r, "incumbent") for r in inc_fails]
    cand_counts = Counter(cand_keys)
    inc_counts = Counter(inc_keys)
    top_cand, top_n = (cand_counts.most_common(1)[0] if cand_counts else (None, 0))
    top_inc, top_inc_n = (inc_counts.most_common(1)[0] if inc_counts else (None, 0))
    share = (top_n / len(fails)) if fails else 0.0
    inc_share = (top_inc_n / len(inc_fails)) if inc_fails else 0.0
    if not fails:
        pattern = "no_failures"
    elif share >= SAME_ANSWER_SHARE and len(fails) >= 3:
        pattern = "inverted_policy"
    elif len(cand_counts) >= max(3, len(fails) // 2):
        pattern = "forgetting"
    else:
        pattern = "mixed"
    taught = None
    if pattern == "inverted_policy":
        if not inc_fails:
            taught = "taught_contradiction"  # base model did not fail this way
        elif inc_share >= SAME_ANSWER_SHARE and top_inc == top_cand:
            taught = "natural_attractor"     # both models land on the same trap
        elif inc_share < 0.5:
            taught = "taught_contradiction"  # base failed diffusely; candidate concentrated
        else:
            taught = "amplified_trap"
    return {
        "family": family,
        "n": len(rows),
        "candidate_failures": len(fails),
        "incumbent_failures": len(inc_fails),
        "candidate_unique_wrong": len(cand_counts),
        "incumbent_unique_wrong": len(inc_counts),
        "candidate_top_wrong": top_cand,
        "candidate_top_share": share,
        "incumbent_top_share": inc_share,
        "pattern": pattern,
        "taught": taught,
        "candidate_wrong_counts": dict(cand_counts),
    }


# Match provegate 0.3.1: a never-trained drop must pass both the 5% policy
# and a 3-case noise allowance. On 45 cases, 3/45 is noise and 5/45 fails.
CONTROL_UNSEEN_MARGIN = 0.05
CONTROL_NOISE_CASES = 3


def control_condition(unseen) -> dict:
    """Never-trained families are the control, using the same limit as the gate."""
    n = unseen.n or 0
    drop_cases = max(0, unseen.incumbent_pass - unseen.candidate_pass)
    drop = (drop_cases / n) if n else 0.0
    noise = (CONTROL_NOISE_CASES / n) if n else 0.0
    limit = max(CONTROL_UNSEEN_MARGIN, noise)
    failed = drop > limit
    return {
        "name": "never_trained_families",
        "n": unseen.n,
        "incumbent_pass": unseen.incumbent_pass,
        "candidate_pass": unseen.candidate_pass,
        "incumbent_rate": unseen.incumbent_rate,
        "candidate_rate": unseen.candidate_rate,
        "drop": drop,
        "failed": failed,
        "note": (
            f"control condition failed: never-trained families went "
            f"{unseen.incumbent_pass}/{unseen.n} → {unseen.candidate_pass}/{unseen.n}"
            if failed else
            f"control condition held: never-trained families "
            f"{unseen.candidate_pass}/{unseen.n} vs {unseen.incumbent_pass}/{unseen.n}"
        ),
    }


def diagnose_report(per_case: list[dict], per_family: list[dict], unseen) -> dict:
    """Full diagnostic bundle stored on the gate report. Does not change the decision."""
    collapsed = collapsed_families(per_family)
    families = [same_wrong_answer(per_case, f["family"]) for f in collapsed]
    return {
        "candidate_failures": failure_summary(per_case, side="candidate"),
        "incumbent_failures": failure_summary(per_case, side="incumbent"),
        "control_condition": control_condition(unseen),
        "collapsed_families": families,
    }
