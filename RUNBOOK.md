# Runbook: a real Molt run

This is the run that produces the numbers for the video and the Devpost page. Everything here happens on your own computer with your own Adaption account. Nothing in it is simulated.

Rough cost of the model calls, from Adaption's published prices (credits per 1M tokens): one exam pass is 139 questions, about 350 input and 80 output tokens each, so about 0.06 credits on `qwen3.5-397b` and under 0.01 on `gemma-4-26b-a4b-it`. A 300-request collection costs less than that. Adaption does not publish what an AutoScientist run costs or how long it takes, so check your credit balance before step 5.

## 1. Set up

```bash
cd molt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt "adaption>=0.17"
export ADAPTION_API_KEY=pt_live_...        # from Adaption: Settings > API keys. Type it here, never in a file you commit.
export MOLT_DB=runs/real.db                # keeps the run's state between commands
```

## 2. See which models you can train

```bash
python -m molt models
```

A smaller base model is cheaper to serve in step 7. If the list has a text model under 10B parameters, you can pin it with `export MOLT_TRAIN_MODEL=<id>`. Otherwise leave it unset and AutoScientist picks.

## 3. Measure the starting point

```bash
python -m molt baseline
```

This asks both hosted models every exam question (94 held-out, 45 from never-trained families) and prints their pass rates. If the cheap model already passes nearly everything, there is little to learn; try `export MOLT_STUDENT_MODEL=qwen4-35b-a3b` or another cheap hosted model and run it again.

## 4. Collect mistakes

```bash
python -m molt collect --n 400
```

Requests go to the cheap model, failures go to the big model, and checked fixes are kept. It stops when the 40th mistake starts a training run and prints the AutoScientist run id. (`export MOLT_BATCH=30` makes the batch smaller.)

## 5. Wait for AutoScientist

```bash
python -m molt status       # run again every so often; a run can take hours
```

`job.status` moves through `pending` and `running` to `succeeded`. `job.model` is the base model it trained. A failed run puts its mistakes back in the queue.

## 6. Download the checkpoint

```bash
python -m molt download --out runs/best-checkpoint.tgz
mkdir -p runs/checkpoint && tar -xzf runs/best-checkpoint.tgz -C runs/checkpoint
ls runs/checkpoint            # adapter_config.json and adapter_model.safetensors mean a LoRA adapter
```

## 7. Serve the trained model

Molt calls any OpenAI-compatible `/v1/chat/completions` endpoint. Two ways that work with a LoRA adapter:

- **vLLM on a rented GPU** (RunPod, Lambda, Modal, a university machine):

  ```bash
  pip install vllm
  vllm serve <job.model from step 5> --enable-lora --lora-modules molt=./runs/checkpoint --max-lora-rank 64
  ```

  The endpoint is `http://<host>:8000/v1` and the model name is `molt`. If the checkpoint is a full model rather than an adapter, run `vllm serve ./runs/checkpoint` instead.

- **A host that serves LoRA adapters** for that base model. Check its docs for the base model, then use its base URL and model name.

Renting a GPU costs money, so that choice is yours.

## 8. Gate it

```bash
export MOLT_CANDIDATE_API_KEY=...          # only if your endpoint needs one
python -m molt attach --base-url http://<host>:8000/v1 --model molt --price-in <price> --price-out <price>
```

Both models answer the whole exam. You get the held-out pass rates with 95% intervals, McNemar's p-value at the per-retrain alpha (`0.05 / 4`) in readable form, the never-trained families check, the per-family floor (25 points, families of at least 5 cases), cost per request, and promote, reject, or inconclusive. API or inference errors are left out of the score; if more than 5% of cases error, the gate refuses to promote or reject. The report also splits failures into wrong rows, SQL that never ran, and errors. After the run finishes, `job.model` is the AutoScientist base; score that untrained base on the same exam before claiming what training did.

```bash
python -m molt registry         # the candidate, run id, and training rows for this look
python -m molt diagnose         # control-condition drop and same-wrong-answer on collapsed families
python -m molt perturb-report   # how many stored fixes still match gold after one row changes
python -m molt mix-preview      # preview a 50/50 mix of passing queries and fixes; does not train
```

## 9. Show the effect (only if promoted; the 29 Dec 2026 live run was rejected, so this step did not apply)

```bash
python -m molt collect --n 200
python -m molt status
```

Fewer requests should now go to the big model. The rollback monitor is watching while this runs.

## 10. Record it

```bash
python -m molt export --out runs/real-$(date +%Y%m%d).json --note "First live Molt run"
```

The file lists the AutoScientist run and dataset ids and carries a checksum. Commit it, and the deployed app lists it as a live recording. Use only numbers from this file in the video and on Devpost.

## Live mode on the deployed app (optional)

Set `ADAPTION_API_KEY` in the host's environment and add `adaption>=0.17` to the image (one line in the `Dockerfile`). Typed questions then reach the real models, limited to 6 a minute per visitor and 60 an hour in total (`MOLT_PER_IP_PER_MIN`, `MOLT_TYPED_PER_HOUR`). Every one of them spends your credits, so leave the key off if you'd rather not.
