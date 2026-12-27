"""Training through Adaption: upload the batch, start AutoScientist, follow it.

AdaptionTrainer uses only calls shown in Adaption's docs (datasets.upload_file,
datasets.get_status, autoscientist.create / get / cancel / download). A run
can take hours, so Molt never blocks on it: it records the run id and checks
on it from the loop's tick.

SimTrainer is the stand-in for demos and tests. It finishes after a few ticks
and its "trained" model is a seeded simulator. Every job it makes is marked
mode="sim".
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict, dataclass, field

from . import dataset as ds
from .models import SimModel


@dataclass
class Job:
    run_id: str
    dataset_id: str
    status: str                      # uploading | pending | running | succeeded | failed | cancelled
    mode: str                        # live | sim
    rows: int
    effective_rows: int
    model: str | None = None
    best_win_rate: float | None = None
    iterations_completed: int | None = None
    max_iterations: int | None = None
    target_win_rate: float | None = None
    download_available: bool = False
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    families: dict = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.status in ("succeeded", "failed", "cancelled")

    def to_dict(self) -> dict:
        return asdict(self)


def _key(batch: ds.Batch) -> str:
    h = hashlib.sha256()
    for r in batch.rows:
        h.update(r["instruction"].encode())
        h.update(r["response"].encode())
    return "molt-" + h.hexdigest()[:24]


class AdaptionTrainer:
    mode = "live"

    def __init__(self, client=None, workdir: str = "runs", model: str | None = None,
                 target_win_rate: float | None = 0.6, max_iterations: int | None = 2,
                 upload_timeout_s: float = 600, sleep=time.sleep):
        self._client = client
        self.workdir = workdir
        self.model = model or os.environ.get("MOLT_TRAIN_MODEL") or None
        self.target_win_rate = target_win_rate
        self.max_iterations = max_iterations
        self.upload_timeout_s = upload_timeout_s
        self.sleep = sleep

    @property
    def client(self):
        if self._client is None:
            from adaption import Adaption
            self._client = Adaption()
        return self._client

    def submit(self, batch: ds.Batch) -> Job:
        os.makedirs(self.workdir, exist_ok=True)
        key = _key(batch)
        path = ds.write_csv(batch, os.path.join(self.workdir, f"{key}.csv"))
        up = self.client.datasets.upload_file(
            path, processing_mode="raw", column_mapping={"prompt": "instruction", "completion": "response"})
        dataset_id = up.dataset_id
        t0 = time.time()
        while True:
            st = self.client.datasets.get_status(dataset_id)
            if st.status == "failed":
                err = getattr(st, "error_data", None)
                raise RuntimeError(f"Adaption ingestion failed: {getattr(err, 'message', None) or 'unknown error'}")
            if st.status == "awaiting_input":
                raise RuntimeError("Adaption dataset is awaiting_input and will not finish ingestion on its own")
            if st.row_count is not None:
                break
            if time.time() - t0 > self.upload_timeout_s:
                raise TimeoutError("Adaption took too long to ingest the batch")
            self.sleep(5)
        kwargs = dict(dataset_id=dataset_id, training_method="instruction", idempotency_key=key,
                      augmentation_domain_rows=batch.augmentation_domain_rows,
                      augmentation_general_rows=batch.augmentation_general_rows)
        if self.model:
            kwargs["model"] = self.model
        if self.target_win_rate is not None:
            kwargs["target_win_rate"] = self.target_win_rate
        if self.max_iterations is not None:
            kwargs["max_iterations"] = self.max_iterations
        run = self.client.autoscientist.create(**kwargs)
        job = Job(run.id, dataset_id, run.status, "live", len(batch.rows), batch.effective_rows,
                  families=dict(batch.families))
        return self._fill(job, run)

    def _fill(self, job: Job, run) -> Job:
        for f in ("status", "model", "best_win_rate", "iterations_completed", "max_iterations",
                  "target_win_rate", "download_available", "error"):
            v = getattr(run, f, None)
            if v is not None:
                setattr(job, f, v)
        if job.done and job.completed_at is None:
            job.completed_at = time.time()
        return job

    def poll(self, job: Job) -> Job:
        return self._fill(job, self.client.autoscientist.get(job.run_id))

    def cancel(self, job: Job) -> None:
        self.client.autoscientist.cancel(job.run_id)

    def download(self, job: Job, path: str) -> str:
        if not job.download_available:
            raise RuntimeError("AutoScientist has no checkpoint to download for this run yet")
        with self.client.autoscientist.with_streaming_response.download(job.run_id) as r:
            r.stream_to_file(path)
        return path


class SimTrainer:
    """Seeded stand-in. Trained skill rises on the families it saw mistakes from."""

    mode = "sim"

    def __init__(self, base: SimModel, ticks_to_finish: int = 3, lift: float = 0.8, half: float = 4.0):
        self.base = base
        self.ticks_to_finish = ticks_to_finish
        self.lift = lift
        self.half = half
        self._ticks: dict[str, int] = {}
        self._gen = 0

    def submit(self, batch: ds.Batch) -> Job:
        self._gen += 1
        rid = f"sim-run-{self._gen}-{_key(batch)[5:13]}"
        self._ticks[rid] = 0
        return Job(rid, f"sim-dataset-{self._gen}", "pending", "sim", len(batch.rows), batch.effective_rows,
                   model="sim/student", target_win_rate=0.6, max_iterations=2, families=dict(batch.families))

    def poll(self, job: Job) -> Job:
        self._ticks[job.run_id] = self._ticks.get(job.run_id, 0) + 1
        t = self._ticks[job.run_id]
        if t >= self.ticks_to_finish:
            job.status, job.iterations_completed, job.download_available = "succeeded", 2, True
            job.best_win_rate = 0.7
            job.completed_at = time.time()
        else:
            job.status, job.iterations_completed = "running", t - 1
        return job

    def cancel(self, job: Job) -> None:
        job.status = "cancelled"

    def trained_model(self, job: Job, incumbent: SimModel) -> SimModel:
        skill = dict(incumbent.skill)
        for fam, k in job.families.items():
            p = skill.get(fam, incumbent.default_skill)
            skill[fam] = p + (1 - p) * self.lift * k / (k + self.half)
        gen = job.run_id.split("-")[2]
        return SimModel(f"sim/molt-student-v{gen}", skill, incumbent.cases, incumbent.price,
                        incumbent.seed, incumbent.default_skill, incumbent.shared)
