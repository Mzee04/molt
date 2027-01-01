"""Small, dependency-free statistics used by the gate and the monitor."""

from __future__ import annotations

import math


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided p-value for k successes in n trials at p = 0.5 (McNemar's exact test)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar_exact(b: int, c: int) -> float:
    """b = candidate right and incumbent wrong; c = the reverse. Ties carry no information."""
    return binom_two_sided(min(b, c), b + c)


def format_p(p: float | None) -> str:
    """Readable p-value for reports: scientific below 0.001, otherwise 4 significant digits."""
    if p is None:
        return "unknown"
    if p == 0:
        return "0"
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.4g}"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


class SPRT:
    """Wald's sequential probability ratio test on a live failure rate.

    H0: failure rate = p0 (what the gate measured). H1: failure rate = p1 (worse).
    Crossing the upper bound means the new model is failing more often than the
    gate promised, so Molt rolls it back. Crossing the lower bound means it is
    holding up; the test then restarts so it keeps watching.
    """

    def __init__(self, p0: float, p1: float, alpha: float = 0.05, beta: float = 0.10):
        if not (0 < p0 < p1 < 1):
            raise ValueError("need 0 < p0 < p1 < 1")
        self.p0, self.p1, self.alpha, self.beta = p0, p1, alpha, beta
        self.upper = math.log((1 - beta) / alpha)
        self.lower = math.log(beta / (1 - alpha))
        self.llr = 0.0
        self.n = 0
        self.failures = 0
        self.accepted_rounds = 0

    def update(self, failed: bool) -> str:
        self.n += 1
        self.failures += int(failed)
        if failed:
            self.llr += math.log(self.p1 / self.p0)
        else:
            self.llr += math.log((1 - self.p1) / (1 - self.p0))
        if self.llr >= self.upper:
            return "rollback"
        if self.llr <= self.lower:
            self.llr = 0.0
            self.accepted_rounds += 1
            return "holding"
        return "watching"

    def to_dict(self) -> dict:
        return {"p0": self.p0, "p1": self.p1, "llr": round(self.llr, 3), "upper": round(self.upper, 3),
                "lower": round(self.lower, 3), "n": self.n, "failures": self.failures,
                "accepted_rounds": self.accepted_rounds}
