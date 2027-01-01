"""Statistics used by Molt.

McNemar, Wilson, readable p-values, and the alpha-spending SPRT come from
provegate 0.3.1. This module re-exports them so older Molt imports keep working.
"""

from __future__ import annotations

from provegate.stats import SPRT, binom_two_sided, mcnemar_exact, wilson
from provegate.types import format_p_value


def format_p(p: float | None) -> str:
    """Readable p-value for reports, matching provegate 0.3.1."""
    if p is None:
        return "unknown"
    return format_p_value(p)
