# Molt: for judges

**Two minutes:** open the app. The banner says which mode it is in. In simulated mode, press **Send 100 requests** three times and watch the tiles: the training batch fills, a run starts, the gate decides, and the share of requests sent to the big model drops after a switch. Then open the **Recorded runs** list and load the live recording, which lists its Adaption AutoScientist run and dataset ids. In that live recording the gate rejected the trained candidate: it passed 25 of 94 held-out questions, against 57 of 94 for the current production model `gemma-4-26b-a4b-it`, so the current model stayed. That comparison shows the candidate was worse on this exam. It does not show which AutoScientist base was trained, and the recording does not store that id. See "The live run" in [README.md](README.md).

**Try to break it:** pick or type a question. The first model answers, Molt runs the SQL against the database, and you see both models' queries, rows, tokens and cost. A built-in question that fails, with a checked fix, joins the next training batch on screen. A typed question has no gold answer, so its mistake is kept for review but not trained on: anyone can type into a public demo. Exam questions (the chips under the box) are answered but never kept, which is how the gate stays honest.

## Technical architecture and engineering depth

- One loop, five parts with clear seams: cascade (`loop.py`), verifier (`verifier.py`), training batch with exam-leak checks (`dataset.py`), AutoScientist client (`trainer.py`), gate and rollback (`gate.py`, `stats.py`). State lives in SQLite and survives restarts.
- AutoScientist is driven only through calls in Adaption's docs: `datasets.upload_file`, `datasets.get_status`, `autoscientist.create` with augmentation rows and an idempotency key derived from the batch, `get`, `cancel`, streaming `download`. A test runs the whole live path against a fake shaped like those calls.
- Runs take hours, so nothing blocks: the server's ticker checks the run and gates the result when it lands. A failed run returns its mistakes and the next one waits for twice the batch.
- Model SQL runs read-only behind three guards: a statement filter, SQLite's authorizer and a 2-second time limit. Provider errors become failed attempts, not crashes.
- 91 tests, including the page script rendering real API responses.

## Innovation

- Adaption's tagline is "Everything intelligent adapts." Their agent plugin trains only when a person asks. Molt closes the loop: the agent decides when it has enough mistakes, trains, and replaces its own model.
- The switch is a statistical decision, not a vibe: paired McNemar exact test on held-out questions, a no-regression check on families it never trained on, and Wald's SPRT after the switch so a model that slips gets rolled back automatically.
- Mistakes are labelled by the environment (the database), not by an LLM judge, so the training data is checked before it is sent.

## Real-world utility and scale

- Any agent with a checkable output fits: tool calls against a schema, extraction against a form, code against tests. The SQL agent is the demo.
- The cost line is the business case: cost per request including big-model fallbacks, before and after the switch, from Adaption's published prices.
- Guardrails: read-only SQL, rate limits and an hourly cap on live questions, keys only in the environment, and recordings with checksums.

## Execution and demo

- Simulated mode is labelled on every screen it touches, and a simulated recording says so in its name, label and tag. Real numbers come only from a live recording that lists its AutoScientist run and dataset ids.

## Where to look

| Claim | File |
|---|---|
| Cascade, mistake keeping, training trigger, promotion, rollback | `molt/loop.py` |
| Read-only SQL and verdicts | `molt/verifier.py` |
| Exam-leak checks and augmentation arithmetic | `molt/dataset.py` |
| AutoScientist calls | `molt/trainer.py` |
| Gate rules and report | `molt/gate.py` |
| Failure reasons, collapse diagnostics, control condition | `molt/diagnose.py` |
| One-row check on training pairs | `molt/perturb.py` |
| McNemar, Wilson, SPRT | provegate 0.3.0, re-exported by `molt/stats.py` |
| Live path test with SDK-shaped fakes | `tests/test_loop.py::test_live_path_waits_for_an_endpoint_then_gates` |
| Real-run steps | `RUNBOOK.md` |
