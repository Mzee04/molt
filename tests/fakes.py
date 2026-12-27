"""Fakes shaped like the parts of the Adaption SDK and an OpenAI-compatible
endpoint that Molt uses, so the live code path runs in tests without network."""

from __future__ import annotations

import types

from molt import agent


class NS(types.SimpleNamespace):
    pass


class FakeResponses:
    def __init__(self, sims: dict, usage=True):
        self.sims = sims          # model name -> SimModel
        self.usage = usage
        self.calls = []

    def create(self, model, instructions, input):
        self.calls.append(model)
        c = self.sims[model].complete(instructions, input)
        u = NS(input_tokens=c.input_tokens, output_tokens=c.output_tokens) if self.usage else None
        return NS(id=f"resp_{len(self.calls)}", output_text=c.text, usage=u)


class FakeDatasets:
    def __init__(self, fail=False, polls_until_rows=2):
        self.uploads = []
        self.fail = fail
        self.polls_until_rows = polls_until_rows
        self._polls = 0

    def upload_file(self, path, processing_mode, column_mapping):
        with open(path) as f:
            lines = f.read().splitlines()
        self.uploads.append({"path": path, "processing_mode": processing_mode,
                             "column_mapping": column_mapping, "header": lines[0]})
        return NS(dataset_id=f"dataset_{len(self.uploads)}")

    def get_status(self, dataset_id):
        self._polls += 1
        if self.fail:
            return NS(status="failed", row_count=None, error_data=NS(message="bad file"))
        if self._polls < self.polls_until_rows:
            return NS(status="processing", row_count=None, error_data=None)
        return NS(status="succeeded", row_count=40, error_data=None)


class FakeStream:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def stream_to_file(self, path):
        with open(path, "wb") as f:
            f.write(b"fake-tgz")
        self.sink.append(path)


class FakeAutoScientist:
    def __init__(self, finish_after=2, end_status="succeeded"):
        self.created = []
        self.finish_after = finish_after
        self.end_status = end_status
        self.gets = {}
        self.downloads = []
        self.with_streaming_response = NS(download=lambda run_id: FakeStream(self.downloads))

    def create(self, **kw):
        self.created.append(kw)
        rid = f"as_run_{len(self.created)}"
        self.gets[rid] = 0
        return NS(id=rid, status="pending", model=kw.get("model", "Qwen/Qwen3.6-27B"), best_win_rate=None,
                  iterations_completed=0, max_iterations=kw.get("max_iterations"),
                  target_win_rate=kw.get("target_win_rate"), download_available=False, error=None)

    def get(self, run_id):
        self.gets[run_id] += 1
        done = self.gets[run_id] >= self.finish_after
        return NS(id=run_id, status=self.end_status if done else "running", model="Qwen/Qwen3.6-27B",
                  best_win_rate=0.72 if done else 0.55, iterations_completed=2 if done else 1, max_iterations=2,
                  target_win_rate=0.6, download_available=done and self.end_status == "succeeded",
                  error="out of credits" if done and self.end_status == "failed" else None)

    def cancel(self, run_id):
        pass


class FakeAdaption:
    def __init__(self, sims, **kw):
        self.responses = FakeResponses(sims, usage=kw.get("usage", True))
        self.datasets = FakeDatasets(fail=kw.get("ingest_fail", False))
        self.autoscientist = FakeAutoScientist(end_status=kw.get("end_status", "succeeded"))


class FakeHTTP:
    """Stands in for httpx: serves /chat/completions from a SimModel."""

    def __init__(self, sim, usage=True):
        self.sim = sim
        self.usage = usage
        self.posts = []

    def post(self, url, json, headers, timeout):
        self.posts.append({"url": url, "json": json, "headers": headers})
        msgs = json["messages"]
        c = self.sim.complete("", msgs[-1]["content"])
        body = {"choices": [{"message": {"content": c.text}}]}
        if self.usage:
            body["usage"] = {"prompt_tokens": c.input_tokens, "completion_tokens": c.output_tokens}

        class R:
            def raise_for_status(self_inner):
                pass

            def json(self_inner):
                return body
        return R()


def question_prompt(q):
    return agent.build_prompt(q)
