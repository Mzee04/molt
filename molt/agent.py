"""The demo agent: answers questions about the shop database by writing SQL.

It stands in for any agent whose answers can be checked. Molt itself only
needs three things from it: a prompt, a way to read the answer, and a check.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import shopdb, verifier
from .models import Completion, ModelClient, SimUnsupported, cost_credits

INSTRUCTIONS = (
    "You are a data analyst for a chain of shops in Nigeria. Answer the question by writing "
    "exactly one SQLite SELECT query against the schema below. Revenue is qty * unit_price * "
    "(1 - discount). Dates are ISO strings. Reply with the query in a ```sql block and nothing else."
)


def build_prompt(question: str) -> str:
    return f"Schema:\n{shopdb.schema_text()}\n\nQuestion: {question.strip()}"


@dataclass
class Attempt:
    model: str
    sql: str | None
    completion: Completion
    cost: float | None
    error: str | None = None

    def to_dict(self) -> dict:
        c = self.completion
        return {"model": self.model, "sql": self.sql, "cost": self.cost, "mode": c.mode, "error": self.error,
                "input_tokens": c.input_tokens, "output_tokens": c.output_tokens,
                "estimated_tokens": c.estimated_tokens, "latency_ms": round(c.latency_ms, 1)}


def attempt(model: ModelClient, question: str) -> Attempt:
    """One answer. A provider error becomes a failed attempt, not a crash."""
    try:
        comp = model.complete(INSTRUCTIONS, build_prompt(question))
    except SimUnsupported:
        raise
    except Exception as e:  # noqa: BLE001 - network, auth, quota: all count as a failed answer
        comp = Completion("", model.name, 0, 0, 0.0, getattr(model, "mode", "live"), True)
        return Attempt(model.name, None, comp, 0.0, f"{type(e).__name__}: {str(e)[:200]}")
    return Attempt(model.name, verifier.extract_sql(comp.text), comp, cost_credits(comp, model.price))


def check(conn, a: Attempt, **kw) -> verifier.Verdict:
    """Verify an attempt; a provider error is its own failure reason."""
    if a.error:
        src = verifier.GOLD if kw.get("gold_rows") is not None else (
            verifier.TEACHER if kw.get("reference_rows") is not None else verifier.EXEC_ONLY)
        return verifier.Verdict(False, "model_error", src, error=a.error)
    return verifier.check(conn, a.sql, **kw)
