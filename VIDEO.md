# Walkthrough video script (about 3 minutes)

The rules ask for the system running end to end. Use only numbers from your live recording (`runs/real-*.json`) or the terminal output of the real run. Where this script says [from your run], read the number off the screen as you record it. Simulated mode may appear only with its banner visible and said out loud.

1. **(0:00–0:10) Open on the split screen.** The app's "Try to break it" panel, live mode. Ask a revenue question. The trained model answers, the check passes, the big model is never called. Say: "This answer came from a model this agent trained on its own mistakes, at a fraction of the big model's price."
2. **(0:10–0:30) The problem.** "Agents pay big-model prices for the same kinds of request forever. Molt puts a cheap model first, checks every answer, and learns from each failure." Point at the loop strip: serve, check, keep, train, gate, switch.
3. **(0:30–1:00) A mistake becomes training data.** Terminal: `python -m molt collect`. Show requests flowing, the escalation rate [from your run], and the moment the 40th mistake starts an AutoScientist run with its run id. Say what goes into the batch: the question, the failed SQL, the big model's fix, checked against the database.
4. **(1:00–1:20) AutoScientist.** Show `python -m molt status` with the run's status and best win rate [from your run], or the run in Adaption's dashboard. Say plainly that a run takes [from your run], so the video cuts to the finished run.
5. **(1:20–1:55) The gate.** Terminal: `python -m molt attach ...`. Read the report: held-out pass rate before and after [from your run], the 95% intervals, McNemar's p [from your run], the never-trained families check, promote or reject. Say: "It only switches if it wins on questions it never trained on."
6. **(1:55–2:20) After the switch.** `python -m molt collect --n 200`: the share sent to the big model drops from [from your run] to [from your run], and cost per 1,000 requests from [from your run] to [from your run]. Mention the rollback monitor watching the live failure rate.
7. **(2:20–2:45) Architecture.** One slide or the README diagram: cascade, verifier, batch with exam-leak checks, AutoScientist, gate, SPRT rollback, SQLite state. Mention the read-only SQL guards and the 58 tests.
8. **(2:45–3:00) Close.** "Adaption's tagline is 'Everything intelligent adapts.' Molt is an agent that does it by itself, and proves each step before it takes it." Show the repo and live links.

If the run was rejected at the gate, keep the video: show the rejection and its reasons. A gate that says no is the point of the gate.
