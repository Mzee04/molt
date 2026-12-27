"""Workload traffic: the training-side cases in a seeded random order, the way
requests arrive in real use (mixed, not grouped by kind). Exam cases are never
sent as traffic."""

from __future__ import annotations

import random


def stream(split, n: int, seed: int = 7):
    rng = random.Random(seed)
    pool = list(split.train)
    out = []
    while len(out) < n:
        rng.shuffle(pool)
        out.extend(pool)
    return out[:n]
