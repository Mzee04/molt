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

from . import agent, perturb

MIN_EFFECTIVE_ROWS = 1_000      # AutoScientist minimum for instruction (SFT) runs
DOMAIN_TARGET = 1_000           # grow the domain rows to at least this many
GENERAL_RATIO = 0.4             # Adaption's suggested share of general rows, against forgetting
NEAR_DUP = 0.95             # same template with new values is allowed; a reworded exam question is not
REPLAY_SHARE = 0.5              # target share of passing queries when mixing a replay buffer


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
    dropped_perturb: int = 0
    replay_rows: int = 0
    fix_rows: int = 0

    @property
    def effective_rows(self) -> int:
        return len(self.rows) + self.augmentation_domain_rows + self.augmentation_general_rows


def augmentation_for(n_rows: int) -> tuple[int, int]:
    """The same arithmetic as Adaption's AutoScientist quickstart."""
    domain_add = max(0, DOMAIN_TARGET - n_rows)
    total_domain = n_rows + domain_add
    general_add = math.ceil(GENERAL_RATIO * total_domain / (1 - GENERAL_RATIO))
    return domain_add, general_add


def _row(question: str, sql: str) -> dict:
    return {"instruction": agent.INSTRUCTIONS + "\n\n" + agent.build_prompt(question),
            "response": f"```sql\n{sql}\n```"}


def _exam_drop(question: str, case_id, exam_ids, exam_qs) -> str | None:
    if case_id in exam_ids:
        return "exact"
    if any(jaccard(question, q) >= NEAR_DUP for q in exam_qs):
        return "near"
    return None


def mix_replay(fix_items: list[dict], replay_items: list[dict], pass_share: float = REPLAY_SHARE) -> list[dict]:
    """Mix passing queries with fixes so the training set is about `pass_share` passes.

    `fix_items` and `replay_items` are already-built training rows, or dicts with
    at least `question` / `fix_sql` or `sql`. Returns a new list; does not train.
    """
    if pass_share <= 0 or not replay_items:
        return list(fix_items)
    if pass_share >= 1:
        return list(replay_items)
    n_fix = len(fix_items)
    n_pass = int(round(n_fix * pass_share / (1.0 - pass_share)))
    n_pass = min(n_pass, len(replay_items))
    # Keep family coverage: take replay rows round-robin by family when present.
    by_fam: dict[str, list] = {}
    for r in replay_items:
        by_fam.setdefault(r.get("family") or "typed", []).append(r)
    picked = []
    families = list(by_fam)
    i = 0
    while len(picked) < n_pass and families:
        fam = families[i % len(families)]
        bucket = by_fam[fam]
        if bucket:
            picked.append(bucket.pop(0))
        if not bucket:
            families.remove(fam)
            if not families:
                break
            i = i % len(families)
            continue
        i += 1
    mixed = []
    # Interleave so a truncated prefix is still mixed.
    fi = pi = 0
    while fi < len(fix_items) or pi < len(picked):
        if fi < len(fix_items):
            mixed.append(fix_items[fi])
            fi += 1
        if pi < len(picked):
            mixed.append(picked[pi])
            pi += 1
    return mixed


def build(mistakes: list[dict], exam_cases, *, conn=None, cases_by_id: dict | None = None,
          replay: list[dict] | None = None, pass_share: float = 0.0) -> Batch:
    exam_ids = {c.id for c in exam_cases}
    exam_qs = [c.question for c in exam_cases]
    rows, ids, fams = [], [], {}
    seen_q = set()
    d_exact = d_near = d_perturb = 0
    fix_items = []
    for i, m in enumerate(mistakes):
        drop = _exam_drop(m["question"], m.get("case_id"), exam_ids, exam_qs)
        if drop == "exact":
            d_exact += 1
            continue
        if drop == "near":
            d_near += 1
            continue
        if conn is not None and cases_by_id is not None:
            case = cases_by_id.get(m.get("case_id")) if m.get("case_id") else None
            if case is not None:
                chk = perturb.survives(conn, case.gold_sql, m.get("fix_sql"),
                                       ordered=bool(case.ordered), seed=i)
                if not chk["kept"]:
                    d_perturb += 1
                    continue
        key = m["question"].strip().lower()
        if key in seen_q:
            ids.append(m["id"])        # same question again: used, not repeated
            continue
        seen_q.add(key)
        item = {**_row(m["question"], m["fix_sql"]), "family": m.get("family") or "typed",
                "kind": "fix", "question": m["question"]}
        fix_items.append(item)
        ids.append(m["id"])
        fams[m.get("family") or "typed"] = fams.get(m.get("family") or "typed", 0) + 1

    replay_items = []
    if replay and pass_share > 0:
        for r in replay:
            drop = _exam_drop(r["question"], r.get("case_id"), exam_ids, exam_qs)
            if drop:
                continue
            key = r["question"].strip().lower()
            if key in seen_q:
                continue
            sql = r.get("sql") or r.get("fix_sql")
            if not sql:
                continue
            replay_items.append({**_row(r["question"], sql), "family": r.get("family") or "typed",
                                 "kind": "pass", "question": r["question"]})
        mixed = mix_replay(fix_items, replay_items, pass_share)
    else:
        mixed = fix_items

    rows = [{"instruction": r["instruction"], "response": r["response"]} for r in mixed]
    n_replay = sum(1 for r in mixed if r.get("kind") == "pass")
    n_fix = sum(1 for r in mixed if r.get("kind") != "pass")
    if n_replay:
        for r in mixed:
            if r.get("kind") == "pass":
                fams[r.get("family") or "typed"] = fams.get(r.get("family") or "typed", 0) + 1
    dom, gen = augmentation_for(len(rows))
    return Batch(rows, ids, d_exact, d_near, fams, dom, gen, d_perturb, n_replay, n_fix)


def write_csv(batch: Batch, path: str) -> str:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instruction", "response"])
        w.writeheader()
        w.writerows(batch.rows)
    return path
