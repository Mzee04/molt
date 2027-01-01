# Molt

**An agent that trains its own cheaper model from its own mistakes, and switches over only when the new model wins on cases it never saw.**

Teams pay big-model prices for the same kinds of request forever. Molt puts a cheap model in front, checks every answer, and keeps each failure together with the big model's checked fix. When enough failures pile up, Molt sends them to [Adaption](https://adaptionlabs.ai)'s AutoScientist, which grows them into a full training set and trains a model on them. The trained model takes over only if it beats the current one on held-out cases in a paired statistical test, and Molt rolls it back if its live failure rate climbs past what the gate promised.

```
serve ──► check ──► keep mistakes ──► train (AutoScientist) ──► gate ──► switch ──► watch
  ▲                                                                                  │
  └──────────────────────────── roll back if live failures climb ◄───────────────────┘
```

Built for the Zyrelyx Global AI Hackathon (December 2026). The hackathon submission is commit [`8acc37c`](https://github.com/Mzee04/molt/tree/zyrelyx-submission) (tag `zyrelyx-submission`), and all of its code was written during the event window.

> **Post-event updates (1 January 2027):** after the deadline, two follow-up changes were merged on `main` based on reader feedback: [#1](https://github.com/Mzee04/molt/pull/1) (failure reasons, one-row data check, replay-mix preview, alpha budget and registry, per-family floor, collapse diagnostics) and [#2](https://github.com/Mzee04/molt/pull/2) (keep every prior holdout vintage out of training). They are not part of the judged submission. To review the submission as it was, use the [`zyrelyx-submission`](https://github.com/Mzee04/molt/tree/zyrelyx-submission) tag.

## What is live and what is not

| Part | Live mode | Simulated mode |
|---|---|---|
| Cheap model, big model | Adaption hosted models (`gemma-4-26b-a4b-it`, `qwen3.5-397b`) through the Responses API | Seeded stand-ins |
| Training | Adaption AutoScientist: dataset upload, augmentation, training run, checkpoint download | A stand-in that finishes in a few seconds |
| Trained model | Your OpenAI-compatible endpoint serving the downloaded checkpoint (Adaption's docs show the checkpoint as a download, not a hosted model) | Seeded stand-in |
| Verifier, gate, rollback, store, web app | Same code in both modes | Same code in both modes |

The web app shows a banner in simulated mode, every simulated gate report says so, and recordings carry their mode and a checksum. Simulated numbers are never presented as results. Real results come only from a live run, recorded with its AutoScientist run and dataset ids (see [RUNBOOK.md](RUNBOOK.md)).

## The live run: the gate found the candidate worse than the current model

The one real run is recorded in [`runs/real-20261229.json`](runs/real-20261229.json). It is labelled `live`, lists its AutoScientist run id (`34b03471-9498-416e-96f1-2345ada3d6ef`) and dataset id (`ddb636b4-f868-46c6-9910-5d0f561201e3`), and its checksum matches. Every number in this section comes from that file.

Molt kept 40 mistakes from the cheap model it was serving (`gemma-4-26b-a4b-it`), all checked against gold queries, and none of them was an exam question. AutoScientist trained a LoRA on them and finished with a best win rate of 0.4097. Adaption defines that number as the adapted model's win rate against its base model on evaluations derived from the training set ([interpreting results](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/)). A rate of 0.4097 means the trained model won about 41% of those comparisons and lost about 59%. That is the trainer signalling that the run failed against its own base, and Molt should have treated it as such.

The recording never stores which AutoScientist base model was trained. The training-status and awaiting-endpoint events list the run id and `best_win_rate`, and they do not list a model id. `gemma-4-26b-a4b-it` is the cheap hosted model Molt served for inference. It is not on Adaption's AutoScientist [supported-models](https://docs.adaptionlabs.ai/autoscientist/supported-models/) list, so the trained checkpoint cannot be assumed to have started from that model.

Molt served the trained checkpoint and compared it with the current production model, `gemma-4-26b-a4b-it`:

| Exam | Current model (`gemma-4-26b-a4b-it`) | Trained candidate |
|---|---|---|
| Held-out questions (94) | 57/94 (60.6%) | 25/94 (26.6%) |
| Never-trained families (45) | 45/45 (100%) | 40/45 (88.9%) |

The gate **rejected** the candidate, and `gemma-4-26b-a4b-it` stayed in place. On the held-out questions the candidate won 12 disagreements and lost 44 (McNemar p = 2.09e-05, a significant difference in the wrong direction). On the never-trained families it fell 11.1 points, past the 5-point limit. It did better on some families (`top3_customer_share` 2/7 to 7/7, `category_rank_in_store` 8/14 to 12/14) and collapsed on others (`category_mom` 13/17 to 0/17, `mom_growth` 13/16 to 0/16).

**What the gate proved.** On this exam, the served candidate was worse than the current production model. That is enough to keep `gemma-4-26b-a4b-it` in place.

**What the gate cannot separate.** The same scores fit two different stories: training made a capable base worse, or AutoScientist started from a weaker model than `gemma-4-26b-a4b-it`. The recording does not say which base was trained, and the untrained base was never scored on this exam.

**The missing experiment.** Score the untrained AutoScientist base model on the same 94 held-out questions and 45 never-trained questions, then compare the trained checkpoint with that base. Without that score, 25/94 against 57/94 is a production comparison, not a measurement of what training did.

Because nothing was promoted, the rollback monitor never started, and there is no "after the switch" cost or escalation change to report.

Two notes for readers of the file. The baseline taken before training scored the cheap model at 58/94 held-out and 42/45 on the never-trained families, and the big model (`qwen3.5-397b`) at 90/94 and 45/45; the gate's own pass scored the cheap model at 57/94 and 45/45. And the recording stores the gate's reasons as first written, including "never-trained families dropped -11.1%"; the app shows that line as "dropped by 11.1%".

## The demo agent

Molt wraps any agent whose answers can be checked. The demo agent answers questions about a seeded retail database (five shops in Lagos, Abuja, Ibadan, Port Harcourt and Kano; 40 products, 300 customers, about 4,800 sales in 2026) by writing SQLite queries.

- **346 questions** from 11 families, each with a hand-written gold query. A verdict is computed by running the model's query read-only and comparing rows with the gold query's rows, so it is a fact about the database, not a model's opinion.
- **Traffic** is the 207 training-side questions in a shuffled stream.
- **The exam** is 94 held-out questions from the same families plus 45 from two families that never appear in training. Exam questions are never kept as mistakes, and every training batch is checked against them by id and by near-identical wording before it leaves Molt.
- **Typed questions** in "Try to break it" have no gold query, so they are checked against the big model's answer and labelled "checked against: big model's answer". Their mistakes are kept for review but not trained on unless `MOLT_TRAIN_ON_TYPED=1`, because anyone can type into a public demo and the big model can be wrong.

## Architecture

```
molt/
  shopdb.py     seeded database and schema text
  workload.py   question families, gold queries, vintage train / held-out / never-trained splits
  verifier.py   read-only SQL execution (statement filter + SQLite authorizer + time limit), row comparison
  models.py     Adaption Responses client, OpenAI-compatible client, seeded simulator, price table
  agent.py      prompt, one attempt, provider errors turned into failed attempts
  loop.py       the cascade, mistake keeping, training trigger, tick, gate hand-off, promotion, rollback
  dataset.py    mistakes to training rows, exam-leak checks, replay mix, Adaption's augmentation arithmetic
  perturb.py    one-row database change: keep a fix only if it still matches gold
  trainer.py    AdaptionTrainer (upload_file, get_status, autoscientist.create/get/cancel/download), SimTrainer
  gate.py       exam scoring, cascade cost, and a thin adapter over provegate's paired decision
  diagnose.py   failure-reason split, same-wrong-answer check, never-trained control signal
  stats.py      re-exports provegate's McNemar, Wilson, readable p-values, and SPRT
  store.py      SQLite: traces, mistakes, replay buffer, candidate registry, events, saved state
  recording.py  export and load runs with provenance and a checksum
  server.py     FastAPI app, rate limits, background ticker
  static/       the page (no build step)
  __main__.py   command line
```

**Request path.** `Molt.handle(question)` sends the question to the current model. The answer's SQL is checked (`agent.check` → `verifier.check`). If it fails, the big model answers; if the big model's answer passes the same check, Molt changes one row in a rolled-back copy of the database and keeps the pair only when the fix still matches gold. Passing train-side answers go into a replay buffer. Every request is stored as a trace with tokens, cost and the verdict's source.

**Training.** Once 40 unused mistakes are waiting (`MOLT_BATCH`), `dataset.build` turns them into prompt and completion rows, drops anything that touches the exam, re-runs the one-row check, and computes augmentation the way Adaption's quickstart does (grow domain rows to 1,000, add 40% general rows against forgetting). `python -m molt mix-preview` shows a 50/50 mix of replayed passes and fixes; that mix is not sent unless `LoopConfig.mix_replay` is on. `AdaptionTrainer.submit` uploads a CSV, waits for ingestion, and starts an AutoScientist instruction run with an idempotency key derived from the batch, so a retry cannot start a second paid run. Runs can take hours, so the loop records the run id and checks on it from `tick()`.

**Gate.** When the run succeeds, the trained model is served on an endpoint and attached. It is asked in one user turn (instructions plus question), the same shape as its training rows. Both models answer every exam question. An API or inference error is an `errored` outcome and is left out of the score; if more than 5% of exam cases error, the gate refuses to promote or reject. Each retrain spends a fixed slice of alpha (`0.05 / 4 = 0.0125`). The first look uses the original held-out vintage; later looks draw a fresh held-out set and still report the original set beside it. On the held-out set the candidate must gain at least 3 points and win McNemar's exact test at the per-retrain alpha. No family with at least 5 scored cases may drop by more than 20 points, matching [provegate 0.3.1](https://github.com/Mzee04/provegate/pull/5). SQL that never ran (`sql_error`, `timeout`, `no_sql`, `unsafe`) stays a scored failure. On the never-trained families it may not drop by more than 5 points, and a drop of at most 3 cases is treated as noise. A candidate that is not proven better and not proven worse is inconclusive, and the current model stays. The report logs why each question failed (wrong rows, SQL that never ran, or an error), stores a registry row for the candidate and its training set, adds diagnostics for collapsed families and the never-trained control, and prints McNemar p-values in readable form (`0.00002`, not a raw float). Wilson 95% intervals and the cost per request including big-model fallbacks are unchanged. The decision itself is imported from provegate.

**Rollback.** After a promotion, provegate's alpha-spending SPRT watches the new model's live failures. H0 is the worst failure rate the gate's 95% interval allows, H1 is 10 points worse. Crossing the upper bound rolls back to the previous model. Each restart spends `alpha / ((k+1)(k+2))`, so watching for a long time does not inflate the false-rollback rate. In tests, a model held at its promised failure rate is falsely rolled back in under 8% of 150-request streams, and a model failing at 40% against a promised 10% is rolled back within 120 requests.

**State.** Traces, mistakes, events, the running job and the current model's endpoint live in SQLite, so a restart picks up where it left off. API keys are read from the environment and never stored.

## Error handling and edge cases

- Model SQL is limited to one read-only `SELECT` or `WITH`: a statement filter, then SQLite's authorizer, then a progress handler that stops a query after 2 seconds. Writes, `PRAGMA`, `ATTACH` and runaway recursive queries are refused and counted as failures.
- A provider error (timeout, auth, quota) becomes a failed attempt with reason `model_error`, not a crash. A cheap-model error escalates; if the big model also fails, nothing is kept. On the exam, that same error is scored as `errored` and left out of the pass rate.
- Failed or cancelled training runs return their mistakes to the queue, and the next run waits for twice the batch, so a broken setup does not keep spending credits.
- Only mistakes checked against a gold answer go into training by default, so typed questions cannot poison a batch.
- Duplicate questions in a batch are used once. A batch that would be empty after the exam checks is not sent.
- The web app limits typed questions per visitor (6 a minute) and in total (60 an hour), because live mode spends the deployer's credits.
- A recording whose checksum no longer matches is shown as changed.

## Run it

```bash
pip install -r requirements.txt
python -m molt serve            # http://localhost:8000, simulated mode (no keys)
python -m pytest -q             # 94 tests
python -m molt perturb-report   # how many kept fixes survive a one-row data change
python -m molt mix-preview      # 50/50 replay mix, no training job
python -m molt registry         # every gated candidate and its training set
python -m molt diagnose         # failure split, control drop, same-wrong-answer
```

In simulated mode, press **Send 100 requests** a few times to watch a batch fill, a run start, the gate decide and the escalation rate drop.

Live mode needs an Adaption API key and an endpoint for the trained model. [RUNBOOK.md](RUNBOOK.md) has every step.

```bash
pip install "adaption>=0.17"
export ADAPTION_API_KEY=...     # never commit it
python -m molt baseline
python -m molt collect --n 300
python -m molt status
```

Deploy: the `Dockerfile` runs on Render (`render.yaml`), Hugging Face Spaces or Fly. Without a key it serves simulated mode and any recordings in `runs/`.

## Tests

94 pytest tests: database determinism, every gold query, the split, SQL extraction and refusal of writes, the authorizer, timeouts, row comparison, McNemar and Wilson against known values, readable p-values, SPRT rollback and false-alarm rate, gate decision rules, the per-family floor, the minimum family size, errored exam outcomes, the error-rate refusal, the per-retrain alpha budget, exam-leak checks, the one-row perturbation check, the replay mix, failure-reason logging, collapse diagnostics, the candidate registry, augmentation arithmetic against Adaption's quickstart, the Adaption trainer against a fake shaped like the SDK calls in Adaption's docs, the OpenAI-compatible client, the full loop in simulated mode, the live path from cascade to AutoScientist to endpoint to gate with fakes, failed-run backoff, provider errors, restarts, the web API with rate limits, recordings and tampering, and the page script rendering real API responses in Node. The Adaption SDK stays optional; CI does not install it.

## Honest limits

- The trained model has to be served somewhere. Adaption's docs show the AutoScientist checkpoint (LoRA files) as a download and list no hosted endpoint for trained models, so live gating needs vLLM, Together or another OpenAI-compatible host.
- An AutoScientist run's length and credit cost are not published. Molt never blocks on a run, but a judge cannot watch a real run finish in a minute; the app replays recorded real runs instead.
- AutoScientist's own `best_win_rate` is measured by Adaption against its base model. A value under 0.5 means the trained model lost more comparisons than it won. The live run recorded 0.4097. Molt's gate still has to score the candidate on its own exam, and it still has to score the untrained base if the question is whether training helped.
- The live recording does not store the AutoScientist base model id. Later runs write `job.model` on the training-status and awaiting-endpoint events.
- Gold queries exist for the built-in questions only. Typed questions are checked against the big model, which can be wrong.
- The SQL agent is a demo. Molt needs only a prompt, a way to read the answer and a check, so the same loop fits any agent with a verifiable output (tool calls against a schema, extraction against a form, code against tests).

## Credits and third-party components

- [Adaption](https://adaptionlabs.ai) Python SDK, hosted models and AutoScientist (live mode). Calls follow [docs.adaptionlabs.ai](https://docs.adaptionlabs.ai).
- [provegate](https://github.com/Mzee04/provegate) 0.3.1 for the paired promotion decision, errored-case handling, minimum family size, and alpha-spending rollback monitor. The dependency is pinned to commit `556fd9b` on `main` ([PR #5](https://github.com/Mzee04/provegate/pull/5)) until the PyPI package is published.
- FastAPI, Uvicorn, httpx, Pydantic, pytest. `molt/stats.py` re-exports provegate's statistics.
- Sources are listed in [docs/SOURCES.md](docs/SOURCES.md).

## AI-tool disclosure

Built with AI tools. Claude (Anthropic) wrote the code, tests and docs from my brief and checked each Adaption call against Adaption's docs. I chose the idea, directed the work and can explain every part of it. The app's own model calls go to Adaption.

## License

MIT
