# Sources

Read on 27 December 2026.

- Adaption docs, getting started (API key from Settings > API keys, `ADAPTION_API_KEY`, `pip install adaption`): https://docs.adaptionlabs.ai/introduction/getting-started/
- AutoScientist quickstart (upload_file with processing_mode="raw" and column_mapping, get_status polling, augmentation arithmetic with a 40% general share, autoscientist.create, wait_for_completion, streaming download): https://docs.adaptionlabs.ai/autoscientist-quickstart/
- Running AutoScientist (parameters: max_iterations 1 to 5, target_win_rate in (0.5, 1], training_method, augmentation rows, idempotency_key; statuses; 1,000-row minimum for instruction runs): https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/
- AutoScientist get (run fields): https://docs.adaptionlabs.ai/api/resources/autoscientist/methods/get
- Download the model (LoRA checkpoint archive; no hosted endpoint described): https://docs.adaptionlabs.ai/autoscientist/download-the-model/
- Supported models: https://docs.adaptionlabs.ai/autoscientist/supported-models/
- Interpreting AutoScientist results (`best_win_rate` is the adapted model's win rate against its base): https://docs.adaptionlabs.ai/autoscientist/interpreting-results/
- Inference quickstart (responses.create): https://docs.adaptionlabs.ai/inference-stacks/quickstart/
- Hosted models and prices in credits per 1M tokens: https://docs.adaptionlabs.ai/inference-stacks/models/
- AutoScientist API announcement: https://adaptionlabs.ai/blog/autoscientist-api
- Hackathon overview, rubric and requirements: https://zyrelyx-global-ai-hackathon.devpost.com/
- Hackathon rules (build window, credit third-party components, no fabricated results): https://zyrelyx-global-ai-hackathon.devpost.com/rules

Statistics: McNemar's exact test is the two-sided binomial test on discordant pairs; the Wilson score interval; Wald's sequential probability ratio test (Wald, 1945).
