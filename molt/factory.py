"""Build a Molt from environment variables.

MOLT_MODE=sim    seeded simulator, no keys, everything labelled simulated (default when no key)
MOLT_MODE=live   Adaption models and AutoScientist; needs ADAPTION_API_KEY

Live settings:
  MOLT_STUDENT_MODEL        cheap hosted model the agent starts on (default gemma-4-26b-a4b-it)
  MOLT_TEACHER_MODEL        big hosted model it falls back to (default qwen3.5-397b)
  MOLT_TRAIN_MODEL          AutoScientist base model id (default: let AutoScientist choose)
  MOLT_CANDIDATE_BASE_URL   OpenAI-compatible endpoint serving the trained checkpoint
  MOLT_CANDIDATE_MODEL      model name on that endpoint
  MOLT_CANDIDATE_API_KEY    key for that endpoint, if it needs one
  MOLT_CANDIDATE_PRICE_IN / _OUT   its price, credits or dollars per 1M tokens, for the cost line
  MOLT_BATCH                mistakes per training batch (default 40)
  MOLT_TRAIN_ON_TYPED=1     also train on typed questions checked only against the big model (off by default)
  MOLT_DB                   SQLite file for traces and events (default molt.db; :memory: for none)
"""

from __future__ import annotations

import os

from . import shopdb, workload
from .loop import LoopConfig, Molt
from .models import SIM_BASE_SKILL, SIM_TEACHER_SKILL, AdaptionModel, OpenAICompatModel, SimModel, env_price
from .store import Store
from .trainer import AdaptionTrainer, SimTrainer


def resolve_mode() -> str:
    m = os.environ.get("MOLT_MODE")
    if m in ("sim", "live"):
        return m
    return "live" if os.environ.get("ADAPTION_API_KEY") else "sim"


def env_candidate(job, incumbent):
    base = os.environ.get("MOLT_CANDIDATE_BASE_URL")
    name = os.environ.get("MOLT_CANDIDATE_MODEL")
    if not base or not name:
        return None
    return OpenAICompatModel(base, name, os.environ.get("MOLT_CANDIDATE_API_KEY"), env_price("MOLT_CANDIDATE"))


def build(mode: str | None = None, db_path: str | None = None, batch: int | None = None,
          sim_ticks: int = 3) -> Molt:
    mode = mode or resolve_mode()
    conn = shopdb.build()
    cases = workload.generate(conn)
    store = Store(db_path if db_path is not None else os.environ.get("MOLT_DB", ":memory:"))
    cfg = LoopConfig(batch_threshold=batch or int(os.environ.get("MOLT_BATCH", "40")),
                     train_on_unverified=os.environ.get("MOLT_TRAIN_ON_TYPED") == "1")
    if mode == "sim":
        index = {c.question: c for c in cases}
        student = SimModel("sim/cheap-model", SIM_BASE_SKILL, index, price=(0.077, 0.26))
        teacher = SimModel("sim/big-model", {}, index, price=(0.55, 3.50),
                           default_skill=SIM_TEACHER_SKILL, shared=0.0)
        trainer = SimTrainer(student, ticks_to_finish=sim_ticks)
        return Molt(conn, store, student, teacher, trainer, trainer.trained_model, cases, cfg)
    try:
        import adaption  # noqa: F401
    except ImportError as e:
        raise SystemExit('live mode needs the Adaption SDK: pip install "adaption>=0.17"') from e
    student = AdaptionModel(os.environ.get("MOLT_STUDENT_MODEL", "gemma-4-26b-a4b-it"))
    teacher = AdaptionModel(os.environ.get("MOLT_TEACHER_MODEL", "qwen3.5-397b"))
    trainer = AdaptionTrainer(workdir=os.environ.get("MOLT_WORKDIR", "runs"))
    molt = Molt(conn, store, student, teacher, trainer, env_candidate, cases, cfg)
    spec = store.get("incumbent_spec")
    if spec and spec.get("kind") == "openai":
        molt.incumbent = OpenAICompatModel(spec["base_url"], spec["model"], os.environ.get("MOLT_CANDIDATE_API_KEY"),
                                           tuple(spec["price"]) if spec.get("price") else None)
        molt.previous = student
        molt._restore_monitor()
        molt.store.event("restored", incumbent=molt.incumbent.name)
    return molt
