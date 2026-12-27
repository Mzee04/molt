"""Model clients: Adaption's hosted models, any OpenAI-compatible endpoint
(for the model AutoScientist trains), and a seeded simulator.

The simulator exists so the loop can be shown and tested without an API key.
Everything it produces is marked mode="sim", and the app shows a banner while
it is in use. Simulated numbers are never presented as results.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Protocol

# Credits per 1M tokens (input, output), from Adaption's Models page, read 27 Dec 2026.
# https://docs.adaptionlabs.ai/inference-stacks/models/
ADAPTION_PRICES = {
    "qwen3.5-397b": (0.55, 3.50),
    "glm-5.2": (1.40, 4.40),
    "deepseek-v4.1-flash-1017": (0.30, 1.20),
    "glm-5.3-flash": (0.15, 0.50),
    "gemma-4-31b-it": (0.09, 0.34),
    "gemma-4-26b-a4b-it": (0.077, 0.26),
    "qwen4-35b-a3b": (0.06, 0.36),
}


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    mode: str                       # live | sim
    estimated_tokens: bool = False  # True when the provider gave no usage and we counted characters
    meta: dict = field(default_factory=dict)


class ModelClient(Protocol):
    name: str
    mode: str
    price: tuple[float, float] | None   # credits per 1M tokens, None if unknown

    def complete(self, instructions: str, prompt: str) -> Completion: ...


def cost_credits(c: Completion, price: tuple[float, float] | None) -> float | None:
    if price is None:
        return None
    return (c.input_tokens * price[0] + c.output_tokens * price[1]) / 1_000_000


def _estimate_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def _usage(obj, *names):
    for n in names:
        v = getattr(obj, n, None)
        if v is None and isinstance(obj, dict):
            v = obj.get(n)
        if isinstance(v, (int, float)):
            return int(v)
    return None


class AdaptionModel:
    """A hosted model on Adaption, via the official SDK's Responses API."""

    mode = "live"

    def __init__(self, model: str, client=None):
        self.name = model
        self.price = ADAPTION_PRICES.get(model)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from adaption import Adaption  # optional dependency: pip install adaption
            self._client = Adaption()
        return self._client

    @property
    def spec(self) -> dict:
        return {"kind": "adaption", "model": self.name}

    def complete(self, instructions: str, prompt: str) -> Completion:
        t0 = time.perf_counter()
        r = self.client.responses.create(model=self.name, instructions=instructions, input=prompt)
        ms = (time.perf_counter() - t0) * 1000
        text = getattr(r, "output_text", None) or ""
        usage = getattr(r, "usage", None)
        it = _usage(usage, "input_tokens", "prompt_tokens") if usage is not None else None
        ot = _usage(usage, "output_tokens", "completion_tokens") if usage is not None else None
        est = it is None or ot is None
        return Completion(text, self.name, it if it is not None else _estimate_tokens(instructions + prompt),
                          ot if ot is not None else _estimate_tokens(text), ms, "live", est,
                          {"response_id": getattr(r, "id", None)})


class OpenAICompatModel:
    """Any /v1/chat/completions endpoint: vLLM, Together, a Hugging Face endpoint.

    Used for the model AutoScientist trains, because Adaption's docs show the
    trained checkpoint as a download, not a hosted model.
    """

    mode = "live"

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 price: tuple[float, float] | None = None, http=None, timeout: float = 60,
                 single_turn: bool = True):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.api_key = api_key
        self.price = price
        self.timeout = timeout
        self._http = http
        # AutoScientist trains on one prompt string (instructions + question), so the trained
        # model is asked the same way: one user turn, no separate system message.
        self.single_turn = single_turn

    @property
    def spec(self) -> dict:
        # the key itself is never stored, only the name of the variable that holds it
        return {"kind": "openai", "base_url": self.base_url, "model": self.name, "price": self.price}

    def complete(self, instructions: str, prompt: str) -> Completion:
        import httpx
        http = self._http or httpx
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if self.single_turn:
            messages = [{"role": "user", "content": instructions + "\n\n" + prompt}]
        else:
            messages = [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}]
        body = {"model": self.name, "temperature": 0, "messages": messages}
        t0 = time.perf_counter()
        r = http.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        j = r.json()
        text = j["choices"][0]["message"]["content"] or ""
        u = j.get("usage") or {}
        it, ot = u.get("prompt_tokens"), u.get("completion_tokens")
        est = it is None or ot is None
        return Completion(text, self.name, it or _estimate_tokens(instructions + prompt),
                          ot or _estimate_tokens(text), ms, "live", est)


def env_price(prefix: str) -> tuple[float, float] | None:
    a, b = os.environ.get(f"{prefix}_PRICE_IN"), os.environ.get(f"{prefix}_PRICE_OUT")
    if a is None or b is None:
        return None
    return (float(a), float(b))


# ---------------------------------------------------------------- simulator

def _u(*parts) -> float:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


class SimUnsupported(Exception):
    """The simulator only knows the generated workload, not free text."""


# Starting skill of the simulated cheap model, by question family.
SIM_BASE_SKILL = {
    # Roughly the live gemma-4-26b-a4b-it pass rate per family on the hardened workload.
    "median_spend": 0.40, "quarter_regulars_revenue": 0.20, "top_per_store": 0.33,
    "category_rank_in_store": 0.79, "top3_customer_share": 0.29, "median_basket": 0.57,
    "category_mom": 0.82, "mom_growth": 0.44, "returning_share": 0.87,
    "busiest_weekday": 0.33, "distinct_products": 1.0,
}
SIM_TEACHER_SKILL = 0.97


def wrong_sql(case, salt: str) -> str:
    """A plausible wrong answer of the kind small models really give."""
    sql = case.gold_sql
    options = []
    if "(1 - s.discount)" in sql:
        options.append(sql.replace("* (1 - s.discount)", ""))          # forgot the discount
    if "s.discount >" in sql:
        options.append(sql.replace("s.discount > 0.", "s.discount > ").replace("s.discount > 0", "s.discount > 1"))
    if "HAVING COUNT(*) >" in sql:
        options.append(sql.replace("HAVING COUNT(*) >", "HAVING COUNT(*) >="))
    if "substr(s.sold_on,1,7) = '2026-" in sql:
        options.append(sql.replace("substr(s.sold_on,1,7) = '2026-0", "substr(s.sold_on,1,7) = '2026-"))
    if "joined_on <" in sql:
        options.append(sql.replace("joined_on <", "joined_on <="))
    if "MIN(s.sold_on)" in sql:
        options.append(sql.replace("JOIN customers c ON c.customer_id = s.customer_id", "JOIN customers c ON c.customer_id = s.store_id"))
    options.append(sql.replace("FROM sales", "FROM sale", 1))              # wrong table name
    return options[int(_u(salt, case.id) * len(options))]


class SimModel:
    """Seeded stand-in for a model. Correct on a case when a shared case draw
    (mostly) falls under its skill for that family."""

    mode = "sim"

    def __init__(self, name: str, skill: dict[str, float], cases: dict, price=(0.077, 0.26),
                 seed: str = "molt", default_skill: float = 0.6, shared: float = 0.85):
        self.name = name
        self.skill = dict(skill)
        self.cases = cases            # question text -> Case
        self.price = price
        self.seed = seed
        self.default_skill = default_skill
        self.shared = shared          # how much its right/wrong pattern follows the case's difficulty draw

    def p(self, family: str) -> float:
        return self.skill.get(family, self.default_skill)

    def correct_on(self, case) -> bool:
        draw = self.shared * _u(self.seed, "case", case.id) + (1 - self.shared) * _u(self.seed, self.name, case.id)
        return draw < self.p(case.family)

    def complete(self, instructions: str, prompt: str) -> Completion:
        q = prompt.rsplit("Question:", 1)[-1].strip()
        case = self.cases.get(q)
        if case is None:
            raise SimUnsupported("the simulator only answers the built-in questions; set ADAPTION_API_KEY for free text")
        sql = case.gold_sql if self.correct_on(case) else wrong_sql(case, self.name)
        text = f"```sql\n{sql}\n```"
        it = _estimate_tokens(instructions + prompt)
        ot = _estimate_tokens(text)
        return Completion(text, self.name, it, ot, 5.0 + 40 * _u(self.name, "lat", case.id), "sim", True)
