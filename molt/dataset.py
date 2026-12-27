"""Turn kept mistakes into an AutoScientist training set.

Each row is the prompt the cheap model got and the fix that passed the check.
Before anything leaves Molt, every row is checked against the held-out and
never-trained cases: exact ids, and questions that are nearly the same text.
A row that would leak an exam question into training is dropped and counted.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass

from . import agent

MIN_EFFECTIVE_ROWS = 1_000      # AutoScientist minimum for instruction (SFT) runs
DOMAIN_TARGET = 1_000           # grow the domain rows to at least this many
GENERAL_RATIO = 0.4             # Adaption's suggested share of general rows, against forgetting
NEAR_DUP = 0.95             # same template with new values is allowed; a reworded exam question is not


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jaccard(a: str, b: str) -> float:
    x, y = _tokens(a), _tokens(b)
    return len(x & y) / len(x | y) if x | y else 1.0


@dataclass
class Batch:
    rows: list[dict]                 # {"instruction": ..., "response": ...}
    mistake_ids: list[int]
    dropped_exact: int
    dropped_near: int
    families: dict[str, int]
    augmentation_domain_rows: int
    augmentation_general_rows: int

    @property
    def effective_rows(self) -> int:
        return len(self.rows) + self.augmentation_domain_rows + self.augmentation_general_rows


def augmentation_for(n_rows: int) -> tuple[int, int]:
    """The same arithmetic as Adaption's AutoScientist quickstart."""
    domain_add = max(0, DOMAIN_TARGET - n_rows)
    total_domain = n_rows + domain_add
    general_add = math.ceil(GENERAL_RATIO * total_domain / (1 - GENERAL_RATIO))
    return domain_add, general_add


def build(mistakes: list[dict], exam_cases) -> Batch:
    exam_ids = {c.id for c in exam_cases}
    exam_qs = [c.question for c in exam_cases]
    rows, ids, fams = [], [], {}
    seen_q = set()
    d_exact = d_near = 0
    for m in mistakes:
        if m.get("case_id") in exam_ids:
            d_exact += 1
            continue
        if any(jaccard(m["question"], q) >= NEAR_DUP for q in exam_qs):
            d_near += 1
            continue
        key = m["question"].strip().lower()
        if key in seen_q:
            ids.append(m["id"])        # same question again: used, not repeated
            continue
        seen_q.add(key)
        rows.append({"instruction": agent.INSTRUCTIONS + "\n\n" + agent.build_prompt(m["question"]),
                     "response": f"```sql\n{m['fix_sql']}\n```"})
        ids.append(m["id"])
        fams[m.get("family") or "typed"] = fams.get(m.get("family") or "typed", 0) + 1
    dom, gen = augmentation_for(len(rows))
    return Batch(rows, ids, d_exact, d_near, fams, dom, gen)


def write_csv(batch: Batch, path: str) -> str:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instruction", "response"])
        w.writeheader()
        w.writerows(batch.rows)
    return path
