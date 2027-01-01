"""Keep a training pair only if the fix still matches gold after one row changes.

A query that happens to return the gold rows on the original database can
still be the wrong query. Changing one sale, discount or price so that
plausible queries diverge, then re-checking the fix, drops those coincidences.
The live database is never left mutated: every change sits inside a SAVEPOINT
that is rolled back.
"""

from __future__ import annotations

import random

from . import verifier

MAX_TRIES = 240


def _candidates(conn, rng: random.Random) -> list[tuple[str, tuple]]:
    sales = [r[0] for r in conn.execute("SELECT sale_id FROM sales")]
    products = [r[0] for r in conn.execute("SELECT product_id FROM products")]
    rng.shuffle(sales)
    rng.shuffle(products)
    out: list[tuple[str, tuple]] = []
    # Strong one-row edits: a +5 qty bump can vanish under ROUND(..., 1) or
    # leave a ranking unchanged, which would make the check inconclusive.
    for pid in products:
        out.append(("UPDATE products SET unit_price = unit_price * 5 + 250 WHERE product_id = ?", (pid,)))
    for sid in sales[:30]:
        out.append(("UPDATE sales SET qty = qty * 20 + 40 WHERE sale_id = ?", (sid,)))
        out.append((
            "UPDATE sales SET discount = 0, qty = qty * 10 + 20 WHERE sale_id = ?",
            (sid,),
        ))
        out.append(("UPDATE sales SET sold_on = date(sold_on, '+1 day') WHERE sale_id = ?", (sid,)))
        out.append(("UPDATE sales SET sold_on = date(sold_on, '+40 days') WHERE sale_id = ?", (sid,)))
        out.append((
            "UPDATE sales SET product_id = CASE WHEN product_id = 1 THEN 2 ELSE 1 END WHERE sale_id = ?",
            (sid,),
        ))
        out.append((
            "UPDATE sales SET store_id = CASE WHEN store_id = 1 THEN 2 ELSE 1 END WHERE sale_id = ?",
            (sid,),
        ))
    return out[:MAX_TRIES]


def survives(conn, gold_sql: str, fix_sql: str | None, *, ordered: bool = False,
             seed: int = 0) -> dict:
    """Return whether `fix_sql` still matches gold after a one-row change.

    kept is True when the fix survives, or when no tried mutation changed the
    gold answer (the check is then inconclusive and the pair is kept).
    """
    if not gold_sql or not fix_sql:
        return {"kept": False, "reason": "missing_sql", "tried": 0, "gold_changed": False}
    orig_gold, err, _ = verifier.run(conn, gold_sql)
    if err or orig_gold is None:
        return {"kept": False, "reason": "gold_failed", "tried": 0, "gold_changed": False,
                "error": err}
    original = verifier.check(conn, fix_sql, gold_rows=orig_gold, ordered=ordered)
    if not original.passed:
        return {"kept": False, "reason": "fix_fails_original", "tried": 0, "gold_changed": False,
                "fix_reason": original.reason}

    rng = random.Random(seed)
    tried = 0
    for sql, params in _candidates(conn, rng):
        tried += 1
        conn.execute("SAVEPOINT perturb")
        try:
            conn.execute(sql, params)
            new_gold, gerr, _ = verifier.run(conn, gold_sql)
            if gerr or new_gold is None:
                continue
            if verifier.same_result(new_gold, orig_gold, ordered):
                continue
            verdict = verifier.check(conn, fix_sql, gold_rows=new_gold, ordered=ordered)
            return {
                "kept": bool(verdict.passed),
                "reason": "survived" if verdict.passed else "failed_perturbation",
                "tried": tried,
                "gold_changed": True,
                "mutation": sql,
                "fix_reason": verdict.reason,
            }
        finally:
            conn.execute("ROLLBACK TO perturb")
            conn.execute("RELEASE perturb")
    return {"kept": True, "reason": "inconclusive", "tried": tried, "gold_changed": False}


def filter_mistakes(conn, mistakes: list[dict], cases_by_id: dict, *, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Split mistakes into those whose fix survives a one-row change, and the drops."""
    kept, dropped = [], []
    for i, m in enumerate(mistakes):
        case = cases_by_id.get(m.get("case_id")) if m.get("case_id") else None
        gold_sql = case.gold_sql if case is not None else None
        if not gold_sql:
            kept.append(m)
            continue
        result = survives(conn, gold_sql, m.get("fix_sql"), ordered=bool(case.ordered), seed=seed + i)
        row = {**m, "perturb": result}
        (kept if result["kept"] else dropped).append(row)
    return kept, dropped
