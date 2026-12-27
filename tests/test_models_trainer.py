import pytest

from fakes import FakeAdaption, FakeHTTP, NS
from molt import agent, dataset, shopdb, workload
from molt.models import (SIM_BASE_SKILL, AdaptionModel, OpenAICompatModel, SimModel, SimUnsupported, cost_credits)
from molt.trainer import AdaptionTrainer, SimTrainer


@pytest.fixture(scope="module")
def world():
    conn = shopdb.build()
    cases = workload.generate(conn)
    idx = {c.question: c for c in cases}
    return conn, cases, idx


def test_sim_model_is_deterministic_and_refuses_free_text(world):
    _, cases, idx = world
    a = SimModel("s", SIM_BASE_SKILL, idx)
    b = SimModel("s", SIM_BASE_SKILL, idx)
    assert [a.correct_on(c) for c in cases] == [b.correct_on(c) for c in cases]
    with pytest.raises(SimUnsupported):
        a.complete(agent.INSTRUCTIONS, agent.build_prompt("what is love"))


def test_sim_skill_roughly_matches_its_setting(world):
    _, cases, idx = world
    m = SimModel("s", {}, idx, default_skill=0.6)
    rate = sum(m.correct_on(c) for c in cases) / len(cases)
    assert 0.5 < rate < 0.7


def test_adaption_model_reads_text_and_usage(world):
    _, cases, idx = world
    sim = SimModel("gemma-4-26b-a4b-it", {}, idx, default_skill=1.0)
    fake = FakeAdaption({"gemma-4-26b-a4b-it": sim})
    m = AdaptionModel("gemma-4-26b-a4b-it", client=fake)
    a = agent.attempt(m, cases[0].question)
    assert a.sql == cases[0].gold_sql and not a.completion.estimated_tokens
    assert a.cost == pytest.approx(cost_credits(a.completion, (0.077, 0.26)))
    fake2 = FakeAdaption({"gemma-4-26b-a4b-it": sim}, usage=False)
    a2 = agent.attempt(AdaptionModel("gemma-4-26b-a4b-it", client=fake2), cases[0].question)
    assert a2.completion.estimated_tokens


def test_openai_compat_model(world):
    _, cases, idx = world
    http = FakeHTTP(SimModel("t", {}, idx, default_skill=1.0))
    m = OpenAICompatModel("https://example.test/v1/", "molt-student", "k", price=(0.1, 0.2), http=http)
    a = agent.attempt(m, cases[3].question)
    assert a.sql == cases[3].gold_sql
    assert http.posts[0]["url"] == "https://example.test/v1/chat/completions"
    assert http.posts[0]["headers"]["Authorization"] == "Bearer k"
    assert http.posts[0]["json"]["temperature"] == 0
    msgs = http.posts[0]["json"]["messages"]
    assert len(msgs) == 1 and msgs[0]["role"] == "user" and msgs[0]["content"].startswith(agent.INSTRUCTIONS)
    assert "api_key" not in str(m.spec) and m.spec["base_url"] == "https://example.test/v1"


def _batch(n=40):
    ms = [{"id": i, "question": f"question number {i} about revenue", "case_id": None, "family": "city_revenue",
           "fix_sql": "SELECT 1"} for i in range(n)]
    return dataset.build(ms, [])


def test_adaption_trainer_uses_the_documented_calls(tmp_path):
    fake = FakeAdaption({})
    t = AdaptionTrainer(client=fake, workdir=str(tmp_path), model="Qwen/Qwen3.6-27B", sleep=lambda s: None)
    job = t.submit(_batch())
    up = fake.datasets.uploads[0]
    assert up["processing_mode"] == "raw"
    assert up["column_mapping"] == {"prompt": "instruction", "completion": "response"}
    assert up["header"] == "instruction,response"
    kw = fake.autoscientist.created[0]
    assert kw["dataset_id"] == "dataset_1" and kw["training_method"] == "instruction"
    assert kw["augmentation_domain_rows"] == 960 and kw["augmentation_general_rows"] == 667
    assert kw["model"] == "Qwen/Qwen3.6-27B" and kw["idempotency_key"].startswith("molt-")
    assert 0.5 < kw["target_win_rate"] <= 1 and 1 <= kw["max_iterations"] <= 5
    assert job.status == "pending" and job.mode == "live" and job.effective_rows == 40 + 960 + 667
    job = t.poll(job)
    assert job.status == "running" and not job.done
    job = t.poll(job)
    assert job.status == "succeeded" and job.best_win_rate == 0.72 and job.download_available
    path = t.download(job, str(tmp_path / "ckpt.tgz"))
    assert open(path, "rb").read() == b"fake-tgz"


def test_same_batch_gets_same_idempotency_key(tmp_path):
    fake = FakeAdaption({})
    t = AdaptionTrainer(client=fake, workdir=str(tmp_path), sleep=lambda s: None)
    t.submit(_batch())
    t.submit(_batch())
    a, b = fake.autoscientist.created
    assert a["idempotency_key"] == b["idempotency_key"] and "model" not in a


def test_failed_ingestion_raises(tmp_path):
    t = AdaptionTrainer(client=FakeAdaption({}, ingest_fail=True), workdir=str(tmp_path), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="bad file"):
        t.submit(_batch())


def test_download_needs_a_checkpoint(tmp_path):
    fake = FakeAdaption({})
    t = AdaptionTrainer(client=fake, workdir=str(tmp_path), sleep=lambda s: None)
    job = t.submit(_batch())
    with pytest.raises(RuntimeError):
        t.download(job, str(tmp_path / "x.tgz"))


def test_sim_trainer_lifts_only_trained_families(world):
    _, _, idx = world
    base = SimModel("s", SIM_BASE_SKILL, idx)
    t = SimTrainer(base, ticks_to_finish=2)
    job = t.submit(_batch(20))
    assert job.mode == "sim"
    t.poll(job)
    assert not job.done
    t.poll(job)
    assert job.status == "succeeded"
    new = t.trained_model(job, base)
    assert new.p("city_revenue") > base.p("city_revenue")
    assert new.p("busiest_weekday") == base.p("busiest_weekday")


def test_awaiting_input_stops_ingestion_wait(tmp_path):
    class DS:
        def upload_file(self, path, processing_mode, column_mapping):
            return NS(dataset_id="ds_await")

        def get_status(self, dataset_id):
            return NS(status="awaiting_input", row_count=None, error_data=None)

    fake = FakeAdaption({})
    fake.datasets = DS()
    t = AdaptionTrainer(client=fake, workdir=str(tmp_path), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="awaiting_input"):
        t.submit(_batch())
    assert fake.autoscientist.created == []
