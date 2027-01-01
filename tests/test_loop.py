import pytest

from fakes import FakeAdaption, FakeHTTP
from molt import factory, shopdb, traffic, workload
from molt.loop import LoopConfig, Molt
from molt.models import SIM_BASE_SKILL, AdaptionModel, OpenAICompatModel, SimModel, SimUnsupported
from provegate.stats import SPRT
from molt.store import Store
from molt.trainer import AdaptionTrainer


def run_traffic(m, n, seed=7):
    for c in traffic.stream(m.split, n, seed):
        m.handle(c.question)
        if m.job:
            m.tick()


def kinds(m):
    return [e["kind"] for e in reversed(m.store.events(500))]


def test_full_loop_in_sim_mode():
    m = factory.build("sim", db_path=":memory:", batch=30)
    assert m.mode == "sim"
    run_traffic(m, 300)
    k = kinds(m)
    assert k[0] == "started" and "training_started" in k and "gated" in k
    assert k.index("training_started") < k.index("gated")
    assert any(x in k for x in ("promoted", "rejected", "inconclusive"))
    st = m.status()
    assert st["stats"]["tasks"] == 300 and st["last_report"]["mode"] == "sim"


def test_escalations_drop_after_a_promotion():
    m = factory.build("sim", db_path=":memory:", batch=40)
    run_traffic(m, 200)
    before = m.store.trace_stats()["escalation_rate"]
    assert "promoted" in kinds(m)
    mark = m.store.last_trace_id()
    run_traffic(m, 200, seed=99)
    after = m.store.trace_stats(mark)["escalation_rate"]
    assert after < before


def test_exam_cases_never_become_training_data():
    m = factory.build("sim", db_path=":memory:", batch=10_000)
    for c in m.split.heldout + m.split.unseen:
        r = m.handle(c.question)
        assert r["exam_case"] and r["mistake_id"] is None
    assert m.store.mistakes() == []
    for c in m.split.train[:80]:
        m.handle(c.question)
    ids = {x["case_id"] for x in m.store.mistakes()}
    exam = {c.id for c in m.split.heldout + m.split.unseen}
    assert ids and not (ids & exam)


def test_mistake_is_kept_only_when_the_fix_passes():
    m = factory.build("sim", db_path=":memory:", batch=10_000)
    for c in m.split.train:
        r = m.handle(c.question)
        if r["route"] == "escalated":
            assert (r["mistake_id"] is not None) == r["teacher"]["verdict"]["passed"]


def test_free_text_needs_live_mode():
    m = factory.build("sim", db_path=":memory:")
    with pytest.raises(SimUnsupported):
        m.handle("How many shops are there?")


def test_rollback_when_live_failures_climb():
    m = factory.build("sim", db_path=":memory:")
    bad = SimModel("sim/broken", {f: 0.05 for f in SIM_BASE_SKILL}, m.incumbent.cases)
    m.previous, m.incumbent = m.incumbent, bad
    m.monitor = SPRT(0.15, 0.25)
    for c in m.split.train:
        if m.handle(c.question)["rolled_back"]:
            break
    assert m.incumbent.name == "sim/cheap-model" and "rolled_back" in kinds(m)
    assert m.store.get("incumbent_spec") is None   # sim models have no endpoint spec


def test_job_survives_a_restart(tmp_path):
    db = str(tmp_path / "m.db")
    m = factory.build("sim", db_path=db, batch=20, sim_ticks=50)
    run_traffic(m, 80)
    assert m.job is not None
    m2 = factory.build("sim", db_path=db, batch=20)
    assert m2.job is not None and m2.job.run_id == m.job.run_id


def _live(tmp_path, end_status="succeeded", candidate=None):
    conn = shopdb.build()
    cases = workload.generate(conn)
    idx = {c.question: c for c in cases}
    sims = {"gemma-4-26b-a4b-it": SimModel("gemma-4-26b-a4b-it", SIM_BASE_SKILL, idx),
            "qwen3.5-397b": SimModel("qwen3.5-397b", {}, idx, default_skill=0.97, shared=0.0)}
    fake = FakeAdaption(sims, end_status=end_status)
    student = AdaptionModel("gemma-4-26b-a4b-it", client=fake)
    teacher = AdaptionModel("qwen3.5-397b", client=fake)
    trainer = AdaptionTrainer(client=fake, workdir=str(tmp_path), sleep=lambda s: None)
    m = Molt(conn, Store(), student, teacher, trainer, candidate, cases, LoopConfig(batch_threshold=30))
    return m, fake, idx


def test_live_path_waits_for_an_endpoint_then_gates(tmp_path):
    m, fake, idx = _live(tmp_path)
    assert m.mode == "live"
    run_traffic(m, 150)
    assert fake.autoscientist.created, "a real-shaped AutoScientist run was created"
    for _ in range(3):
        m.tick()
    assert m.awaiting_candidate is not None and "awaiting_endpoint" in kinds(m)
    skill = {f: min(0.95, p + 0.35) for f, p in SIM_BASE_SKILL.items()}
    http = FakeHTTP(SimModel("molt-student-v1", skill, idx))
    cand = OpenAICompatModel("https://gpu.example/v1", "molt-student-v1", http=http, price=(0.05, 0.2))
    out = m.attach_candidate(cand)
    assert out["decision"] == "promote" and m.incumbent is cand
    assert m.store.get("incumbent_spec")["base_url"] == "https://gpu.example/v1"
    assert m.last_report.mode == "live"


def test_failed_run_returns_its_mistakes_and_backs_off(tmp_path):
    m, fake, _ = _live(tmp_path, end_status="failed")
    for c in traffic.stream(m.split, 400):
        if m.handle(c.question)["training_started"]:
            break
    run_id = m.job.run_id
    assert [x for x in m.store.mistakes() if x["run_id"] == run_id]
    for _ in range(3):
        m.tick()
    assert m.job is None and "training_ended" in kinds(m)
    assert not [x for x in m.store.mistakes() if x["run_id"] == run_id]
    assert not m.maybe_train(), "a failed run does not restart at once on the same mistakes"
    assert len(fake.autoscientist.created) == 1


def test_attach_without_a_finished_run_is_refused(tmp_path):
    m, _, _ = _live(tmp_path)
    with pytest.raises(RuntimeError):
        m.attach_candidate(m.teacher)


class Flaky:
    name, mode, price = "flaky", "live", (0.1, 0.1)

    def complete(self, instructions, prompt):
        raise TimeoutError("provider timed out")


def test_provider_errors_fail_softly():
    m = factory.build("sim", db_path=":memory:")
    m.incumbent = Flaky()
    r = m.handle(m.split.train[0].question)
    assert r["route"] == "escalated" and r["student"]["verdict"]["reason"] == "model_error"
    assert "timed out" in r["student"]["error"]
    m.teacher = Flaky()
    r = m.handle(m.split.train[1].question)
    assert not r["passed"] and r["mistake_id"] is None


def test_typed_mistakes_are_held_back_from_training(tmp_path):
    m, fake, idx = _live(tmp_path)
    m.config.batch_threshold = 1
    cheap = fake.responses.sims["gemma-4-26b-a4b-it"]
    case = next(c for c in m.split.train if not cheap.correct_on(c))
    del m.by_question[case.question]           # treat it as typed: no gold answer to check against
    r = m.handle(case.question)
    assert r["student"]["verdict"]["source"] == "teacher_agreement"
    assert r["mistake_id"] is not None and not r["trainable"]
    assert not fake.autoscientist.created
    assert m.status()["mistakes_waiting"] == 0


def test_live_promotion_monitor_survives_a_restart(tmp_path, monkeypatch):
    from molt.models import OpenAICompatModel
    db = str(tmp_path / "live.db")
    m, fake, idx = _live(tmp_path)
    m.store = __import__("molt.store", fromlist=["Store"]).Store(db)
    # reuse the in-memory loop but persist through a file by rebuilding state after promotion
    run_traffic = None
    from molt import traffic
    for c in traffic.stream(m.split, 400):
        if m.handle(c.question)["training_started"]:
            break
    for _ in range(4):
        m.tick()
    assert m.awaiting_candidate is not None
    skill = {f: min(0.95, p + 0.35) for f, p in SIM_BASE_SKILL.items()}
    http = FakeHTTP(SimModel("molt", skill, idx))
    cand = OpenAICompatModel("https://gpu.example/v1", "molt", http=http, price=(0.05, 0.2))
    out = m.attach_candidate(cand)
    assert out["decision"] == "promote" and m.monitor is not None
    m.handle(m.split.train[0].question)
    saved_n = m.monitor.n
    gen = m.generation
    # simulate process restart: new store on same file, live factory restores endpoint then monitor
    monkeypatch.setenv("MOLT_MODE", "live")
    # CI does not install the Adaption SDK. Stub the import so factory.build can
    # restore the saved endpoint and monitor. This path does not call Adaption.
    import sys
    import types
    if "adaption" not in sys.modules:
        monkeypatch.setitem(sys.modules, "adaption", types.ModuleType("adaption"))
    m2 = factory.build(db_path=db)
    assert m2.incumbent.name == "molt"
    assert m2.generation == gen
    assert m2.monitor is not None and m2.monitor.n == saved_n
    assert m2.previous is not None


def test_failed_training_start_backs_off_instead_of_retrying_every_request(tmp_path):
    m, fake, _ = _live(tmp_path)
    m.config.batch_threshold = 2
    m.config.start_backoff_s = 300.0
    calls = {"n": 0}
    orig_submit = m.trainer.submit

    def flaky_submit(batch):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("upload failed: 503")
        return orig_submit(batch)

    m.trainer.submit = flaky_submit
    cheap = fake.responses.sims["gemma-4-26b-a4b-it"]
    failing = [c for c in m.split.train if not cheap.correct_on(c)]
    for c in failing[:2]:
        m.handle(c.question)
    assert calls["n"] == 1
    assert m.job is None
    assert m.failed_in_row == 1
    assert m.status()["mistakes_waiting"] == 2
    ev = [e for e in m.store.events() if e["kind"] == "training_failed_to_start"]
    assert ev and ev[0]["failed_in_row"] == 1 and ev[0]["retry_after_s"] == 300.0

    # Subsequent requests must NOT re-upload on every request, even with more mistakes
    for c in failing[2:6]:
        r = m.handle(c.question)
        assert not r["training_started"]
    assert calls["n"] == 1

    # Once cooldown expires and enough mistakes exist (>= 2 * (1 + 1) = 4), submit succeeds
    m._next_train_attempt_at = 0.0
    assert m.maybe_train() is True
    assert calls["n"] == 2 and m.job is not None


def test_async_train_does_not_block_handle_or_status(tmp_path):
    import threading
    import time

    m, fake, _ = _live(tmp_path)
    m.config.batch_threshold = 2
    m.config.async_train = True
    started_evt = threading.Event()
    release_evt = threading.Event()
    orig_submit = m.trainer.submit

    def slow_submit(batch):
        started_evt.set()
        assert release_evt.wait(timeout=5.0)
        return orig_submit(batch)

    m.trainer.submit = slow_submit
    cheap = fake.responses.sims["gemma-4-26b-a4b-it"]
    failing = [c for c in m.split.train if not cheap.correct_on(c)]
    t0 = time.monotonic()
    r1 = m.handle(failing[0].question)
    r2 = m.handle(failing[1].question)
    elapsed = time.monotonic() - t0
    assert not r1["training_started"] and r2["training_started"]
    assert elapsed < 1.0
    assert started_evt.wait(timeout=2.0)

    # While submit is blocked in the worker, handle() and status() still respond immediately
    t1 = time.monotonic()
    st = m.status()
    r3 = m.handle(failing[2].question)
    assert time.monotonic() - t1 < 1.0
    assert st["training_starting"] is True
    assert r3["training_started"] is False

    release_evt.set()
    m._start_thread.join(timeout=5.0)
    assert m.status()["training_starting"] is False
    assert m.job is not None
    assert "training_started" in kinds(m)


def test_async_train_failure_clears_starting_and_applies_backoff(tmp_path):
    import threading

    m, fake, _ = _live(tmp_path)
    m.config.batch_threshold = 2
    m.config.async_train = True
    m.config.start_backoff_s = 120.0
    calls = {"n": 0}

    def boom_submit(batch):
        calls["n"] += 1
        raise RuntimeError("autoscientist.create 500")

    m.trainer.submit = boom_submit
    cheap = fake.responses.sims["gemma-4-26b-a4b-it"]
    failing = [c for c in m.split.train if not cheap.correct_on(c)]
    m.handle(failing[0].question)
    r2 = m.handle(failing[1].question)
    assert r2["training_started"] is True
    m._start_thread.join(timeout=5.0)
    assert m.status()["training_starting"] is False
    assert m.job is None and m.failed_in_row == 1
    assert m.status()["mistakes_waiting"] == 2
    assert "training_failed_to_start" in kinds(m)
    # Next request does not retry
    assert m.handle(failing[2].question)["training_started"] is False
    assert calls["n"] == 1
