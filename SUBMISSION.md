# Molt: Zyrelyx Global AI Hackathon submission answers

Drafted 27 Dec 2026 to copy into Devpost. Fill every [bracket] from the live run before submitting. Deadline: Thu 31 Dec 2026, 8:45 PM IST (4:15 PM WAT). Plan: submit by noon WAT.

## Project name
Molt

## Tagline
An agent that trains its own cheaper model from its own mistakes, and switches only when the new model wins on cases it never saw.

## Links
- Live deployment: [Render / Hugging Face Space URL]
- Repository (public): [https://github.com/Mzee04/molt]
- Walkthrough video: [YouTube or Loom URL]

## Inspiration
Teams pay big-model prices for the same kinds of request forever, even when most of those requests are routine. Adaption's AutoScientist can train a model from your data, but someone still has to notice the failures, collect them, start the run, check the result and decide to switch. That is an agent's job.

## What it does
Molt sits in front of an agent. A cheap model answers first and a verifier checks every answer. When the cheap model fails, the big model answers, and if its fix passes the same check the pair is kept. Once 40 mistakes are kept, Molt sends them to Adaption, where AutoScientist grows them into a full training set and trains a model. The trained model takes over only if it beats the current one on held-out questions in a paired McNemar test and does not get worse on families it never trained on. After the switch, a sequential test watches its live failure rate and rolls it back if that climbs.

In the live run (recorded in runs/real-20261229.json), Molt kept 40 mistakes from the cheap model it was serving, gemma-4-26b-a4b-it, and sent them to AutoScientist (run id 34b03471-9498-416e-96f1-2345ada3d6ef). Before training, the cheap model passed 58 of 94 held-out questions and the big model, qwen3.5-397b, passed 90 of 94. AutoScientist finished with best_win_rate 0.4097, meaning the trained model lost about 59% of comparisons against its own base. The recording does not store which trainable base AutoScientist used, and gemma-4-26b-a4b-it is not on Adaption's trainable-model list. The served candidate then faced the gate against the current production model: 25 of 94 held-out questions, against 57 of 94 (it won 12 disagreements and lost 44, McNemar p = 2.09e-05). On the 45 questions from families it never trained on, it passed 40, against 45 for the current model. The gate rejected it, and the current model stayed in place. That proves the candidate was worse than production on this exam. It does not separate bad training from a weaker starting model. The missing experiment is scoring the untrained AutoScientist base on the same exam. Because nothing was switched, there is no after-switch change in cost or escalation to report.

## How we built it
Python, FastAPI and SQLite, with a plain HTML page. The demo agent writes SQL over a seeded database of five Nigerian shops, so every verdict is computed by running the query read-only and comparing rows with a hand-written gold query. Adaption's SDK provides the hosted models (`gemma-4-26b-a4b-it` first, `qwen3.5-397b` as fallback) and AutoScientist (`datasets.upload_file`, `autoscientist.create` with augmentation and an idempotency key, `get`, `download`). The trained checkpoint is served on an OpenAI-compatible endpoint. Statistics (McNemar exact, Wilson intervals, Wald's SPRT) are written from scratch. 90 tests cover the verifier, the statistics, the gate, the exam-leak checks, the live path against SDK-shaped fakes, the web API and the page script.

## Challenges
- An AutoScientist run takes far longer than a demo, so nothing in Molt waits on it: the run id is stored, a ticker checks it, and the gate runs when the checkpoint is served. The app replays recorded live runs for judges.
- Adaption's docs show the trained checkpoint as a download, not a hosted model, so Molt talks to the trained model through any OpenAI-compatible endpoint.
- Keeping the gate honest: exam questions are never kept as mistakes, every batch is checked against the exam by id and near-identical wording, and two whole families never appear in training.
- The rules disqualify made-up results, so simulated mode is labelled everywhere, and recordings carry their mode, their Adaption run ids and a checksum.

## Accomplishments
A closed loop from a failed answer to a trained and gated replacement, with a statistical reason for every decision. In the live run that decision was a rejection: the candidate scored 25/94 against the current model's 57/94, so it never reached users.

## What we learned
A gate comparison against the current production model is not the same as a measurement of what training did. The candidate improved on some families (top3_customer_share went from 2 of 7 to 7 of 7) and collapsed on others (category_mom went from 13 of 17 to 0 of 17, mom_growth from 13 of 16 to 0 of 16). AutoScientist's own best win rate for the run was 0.4097, a loss against its base, which is why that number has to be read and why the untrained base still needs to be scored.

## What's next
Verifiers for other agents (tool calls against a schema, extraction against a form, code against tests), warm starts from the previous checkpoint, and per-family routing so a trained model takes over only the kinds of request it has proved itself on.

## Built with
python, fastapi, sqlite, adaption, autoscientist, httpx, pytest

## Architecture and setup summary
See README.md (architecture, error handling, how to run) and RUNBOOK.md (the live run).

## Third-party components
Adaption SDK, hosted models and AutoScientist; FastAPI; Uvicorn; httpx; Pydantic; pytest. Listed in README.md under "Credits and third-party components".

## AI-tool disclosure
Built with AI tools. Claude (Anthropic) wrote the code, tests and docs from my brief. I chose the idea, directed the work and can explain every part.

## Team
Solo: Toyyib Olamilekan
