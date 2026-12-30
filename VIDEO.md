# Walkthrough video script (about 3 minutes)

The rules ask for the system running end to end. Use only numbers from your live recording (`runs/real-*.json`) or the terminal output of the real run. Simulated mode may appear only with its banner visible and said out loud.

The live run was rejected at the gate, so the video tells that story: the gate caught a bad update. Numbers below are from `runs/real-20261229.json`.

1. **(0:00–0:10) Open on the gate's verdict.** Show the recorded live run in the app, opened at the gate step, with the "Recorded live run" label visible. Say: "This agent trained a new model on its own mistakes. Then its gate refused to let it go live. Here is why."
2. **(0:10–0:30) The problem.** "Agents pay big-model prices for the same kinds of request forever. Molt puts a cheap model first, checks every answer, and learns from each failure. But a trained model only takes over if it wins on questions it never saw." Point at the loop strip: serve, check, keep, train, gate, switch.
3. **(0:30–1:00) A mistake becomes training data.** Show the timeline of the recorded run: 122 requests went through the cheap model, gemma-4-26b-a4b-it, and 40 mistakes were kept, each with the big model's fix checked against the database. The 40th started AutoScientist run 34b03471-9498-416e-96f1-2345ada3d6ef. Say what goes into the batch: the question, the failed SQL, the big model's fix.
4. **(1:00–1:20) AutoScientist.** Show the run finishing in the timeline, with AutoScientist's own best win rate of 0.4097. Say: "That number is Adaption's own measure. Molt does not trust it. It runs its own exam."
5. **(1:20–2:05) The gate says no.** Show the gate report from the recording. Held-out questions: the current model passed 57 of 94, the trained model 25 of 94. The trained model won 12 disagreements and lost 44, McNemar p = 2.09e-05. Never-trained families: 45 of 45 before, 40 of 45 after. Decision: rejected, and gemma-4-26b-a4b-it stays. Show the per-family table: top3_customer_share went from 2 of 7 to 7 of 7, but category_mom went from 13 of 17 to 0 of 17 and mom_growth from 13 of 16 to 0 of 16. Say: "A gate that says no is the point of the gate."
6. **(2:05–2:20) Honest split.** Say that simulated mode exists for trying the loop without keys, and show it only with its banner visible and called simulated out loud. Do not quote any simulated number.
7. **(2:20–2:45) Architecture.** One slide or the README diagram: cascade, verifier, batch with exam-leak checks, AutoScientist, gate, SPRT rollback, SQLite state. Mention the read-only SQL guards and the 67 tests.
8. **(2:45–3:00) Close.** "Adaption's tagline is 'Everything intelligent adapts.' Molt is an agent that does it by itself, and proves each step before it takes it." Show the repo and live links.

