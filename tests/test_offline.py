import http.client
import io
import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest
from google.genai import errors as gemini_errors
from google.genai import types as gemini_types

from eval.validate import check, fact_tokens
from rag.answer import GROUNDED, UNGROUNDED, VERDICT, answer, judge, rewrite
from rag.models import LLM, FakeReranker, LLMError, transient

HISTORY = [{"role": "user", "content": "How many sick days do we get?"}, {"role": "assistant", "content": "10 per year."}]


class FakeClient:
    """Answers say how many excerpts they were given ("excerpts=3"), or `text` if set. The judge's verdict
    is `verdict(prompt)`."""

    def __init__(self, text: str | None = None, verdict=lambda prompt: True, stop_reason: str = "end_turn") -> None:
        self.text, self.verdict, self.stop_reason, self.calls = text, verdict, stop_reason, []
        self.messages = self

    def create(self, **request):
        self.calls.append(request)
        prompt = request["messages"][0]["content"]
        if "format" in request["output_config"]:
            text = json.dumps({"correct": self.verdict(prompt), "reason": "r"})
        else:
            text = self.text if self.text is not None else f"excerpts={prompt.count('<excerpt>')}"
        return SimpleNamespace(stop_reason=self.stop_reason, model=request["model"],
                               content=[SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def test_repository_data_is_valid():
    assert check() == []


def test_no_retrieval_route_answers_without_excerpts(tmp_path):
    client = FakeClient()
    llm = LLM(client, tmp_path)
    answer(llm, "What is the capital of Japan?", None, [])
    assert client.calls[0]["system"] == UNGROUNDED and "<excerpt>" not in client.calls[0]["messages"][0]["content"]
    excerpt = {"document_id": "employee-handbook", "section": "Sick leave", "content": "10 paid sick days."}
    assert answer(llm, "And do they carry over?", [excerpt], HISTORY)["text"] == "excerpts=1"
    request = client.calls[1]
    assert request["system"] == GROUNDED and "temperature" not in request and request["output_config"] == {"effort": "low"}
    assert "<conversation>\nuser: How many sick days do we get?\nassistant: 10 per year.\n</conversation>" in \
        request["messages"][0]["content"]


def test_rewrite_and_judge_see_the_conversation(tmp_path):
    client = FakeClient("Do unused sick days carry over to the next year?")
    llm = LLM(client, tmp_path)
    assert rewrite(llm, "And do they carry over?", HISTORY)["text"].startswith("Do unused sick days")
    verdict = judge(llm, "And do they carry over?", "No.", "No, they don't.", HISTORY)
    assert verdict["correct"] and "user: How many sick days" in client.calls[1]["messages"][0]["content"]
    assert client.calls[1]["output_config"]["effort"] == "high"


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_responses_raise_with_their_cost_and_are_not_cached(tmp_path, stop_reason):
    client = FakeClient(stop_reason=stop_reason)
    llm = LLM(client, tmp_path)
    for _ in range(2):
        with pytest.raises(LLMError) as raised:
            rewrite(llm, "And then?", HISTORY)
    assert raised.value.input_tokens == 100 and len(client.calls) == 2 and not list(tmp_path.iterdir())


def test_empty_end_turn_reply_raises_and_is_not_cached(tmp_path):
    client = FakeClient(text=" ")
    llm = LLM(client, tmp_path)
    for _ in range(2):
        with pytest.raises(LLMError, match="empty response") as raised:
            answer(llm, "What is 2 + 2?", None, [])
    assert raised.value.output_tokens == 20 and len(client.calls) == 2 and not list(tmp_path.iterdir())


def test_bad_key_or_model_errors_are_not_transient():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    def status(cls, code):
        return cls("x", response=httpx.Response(code, request=request), body=None)
    assert transient(anthropic.APIConnectionError(request=request))
    assert transient(status(anthropic.RateLimitError, 429)) and transient(status(anthropic.InternalServerError, 503))
    assert not transient(status(anthropic.AuthenticationError, 401)) and not transient(status(anthropic.NotFoundError, 404))


def test_fake_reranker_orders_by_query_word_overlap():
    chunks = [{"content": "parking garage"}, {"content": "sick days carry over"}, {"content": "sick leave"}]
    assert [c["content"] for c in FakeReranker().rerank("do sick days carry over", chunks)] == [
        "sick days carry over", "sick leave", "parking garage"]


def test_real_model_client_requires_explicit_model_ids(monkeypatch):
    import pytest
    monkeypatch.delenv("GENERATOR_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    with pytest.raises(ValueError, match="GENERATOR_MODEL"):
        LLM()


class FakeGemini:
    """Stands in for google.genai.Client: answers every call with `text` and the given finish reason."""

    def __init__(self, text: str, finish: str = "STOP") -> None:
        self.text, self.finish, self.calls = text, finish, []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=gemini_types.FinishReason[self.finish])], text=self.text,
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=30),
            model_version=f"{model}-001", prompt_feedback=None)


def test_gemini_models_use_thinking_levels_and_refused_answers_are_not_cached(tmp_path):
    gemini = FakeGemini("Tokyo.")
    result = LLM(cache_dir=tmp_path / "ok", gemini=gemini).complete(
        "gemini-test-flash", UNGROUNDED, "What is the capital of Japan?", effort="low", max_tokens=8192)
    config = gemini.calls[0]["config"]
    assert config.thinking_config.thinking_level == gemini_types.ThinkingLevel.LOW and config.temperature is None
    assert result["text"] == "Tokyo." and result["output_tokens"] == 50  # thinking is billed as output
    with pytest.raises(LLMError) as raised:
        LLM(cache_dir=tmp_path / "cut", gemini=FakeGemini("Tok", "MAX_TOKENS")).complete(
            "gemini-test-flash", "s", "p", effort="low", max_tokens=5)
    assert raised.value.output_tokens == 50 and not (tmp_path / "cut").exists()
    assert transient(gemini_errors.ClientError(429, {"error": {"message": "quota"}}))
    daily = {"error": {"message": "quota", "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}
    assert not transient(gemini_errors.ClientError(429, daily))
    assert not transient(gemini_errors.ClientError(400, {"error": {"message": "unknown model"}}))


def test_openai_compatible_backend_maps_request_caches_and_rejects_non_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("GENERATOR_MODEL", "open-gen")
    monkeypatch.setenv("JUDGE_MODEL", "open-judge")
    requests_seen = []
    finish = {"reason": "stop", "content": json.dumps({"correct": True, "reason": "ok"})}

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self, n: int = -1) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        requests_seen.append((req.full_url, body))
        return FakeResponse({
            "model": body["model"],
            "choices": [{"finish_reason": finish["reason"], "message": {"content": finish["content"]}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        })

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = LLM(cache_dir=tmp_path)
    res1 = llm.complete("open-judge", "sys", "usr", effort="high", max_tokens=256, schema=VERDICT)
    res2 = llm.complete("open-judge", "sys", "usr", effort="high", max_tokens=256, schema=VERDICT)
    assert res1["cached"] is False and res2["cached"] is True and len(requests_seen) == 1
    assert res1["input_tokens"] == 120 and res1["output_tokens"] == 30
    url, body = requests_seen[0]
    assert url == "http://127.0.0.1:8000/v1/chat/completions"
    assert "effort" not in body
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "verdict", "schema": VERDICT, "strict": True}}

    # Different effort misses the cache even though effort is omitted from the HTTP body.
    res3 = llm.complete("open-judge", "sys", "usr", effort="low", max_tokens=256, schema=VERDICT)
    assert res3["cached"] is False and len(requests_seen) == 2

    # Non-stop finish_reason raises LLMError carrying token usage and is not cached.
    finish["reason"] = "length"
    with pytest.raises(LLMError) as raised:
        llm.complete("open-gen", "sys", "other", effort="low", max_tokens=16)
    assert raised.value.input_tokens == 120 and raised.value.output_tokens == 30

    # Transient error classification for urllib errors.
    assert transient(urllib.error.URLError("connection refused"))
    assert transient(urllib.error.HTTPError(url, 429, "Too Many", {}, io.BytesIO()))
    assert transient(urllib.error.HTTPError(url, 503, "Unavailable", {}, io.BytesIO()))
    assert not transient(urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO()))
    assert not transient(urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO()))


def test_fact_tokens_extracts_dates_and_numbers():
    toks = fact_tokens("14 September; kept 18 months or 1,500 cycles; within 3 days; at 10:00 for SEV1.")
    assert {"14 september", "18", "1500", "3"} <= toks  # small numbers are facts too ("after 3 days")
    assert "1" not in toks and "10" not in toks  # parts of "SEV1" and "10:00", not standalone numbers
    assert "10:00" in toks  # clock times are facts too


def test_openai_compatible_cache_keys_on_normalized_endpoint_and_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("GENERATOR_MODEL", "open-gen")
    monkeypatch.setenv("JUDGE_MODEL", "open-judge")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("JUDGE_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("GEN_REVISION", raising=False)
    monkeypatch.delenv("JUDGE_REVISION", raising=False)
    calls = []

    class FakeResp:
        def __init__(self, model: str) -> None:
            self._data = json.dumps({
                "model": model,
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode("utf-8")

        def read(self, n: int = -1) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        calls.append(req.full_url)
        return FakeResp(body["model"])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = LLM(cache_dir=tmp_path)

    r1 = llm.complete("open-gen", "sys", "usr", effort="low", max_tokens=64)
    assert r1["cached"] is False and len(calls) == 1

    # Normalized equivalent URL (uppercase scheme + trailing slash) hits the same cache entry.
    monkeypatch.setenv("OPENAI_BASE_URL", "HTTP://127.0.0.1:8000/v1/")
    r2 = llm.complete("open-gen", "sys", "usr", effort="low", max_tokens=64)
    assert r2["cached"] is True and len(calls) == 1

    # Different endpoint misses cache.
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1")
    r3 = llm.complete("open-gen", "sys", "usr", effort="low", max_tokens=64)
    assert r3["cached"] is False and len(calls) == 2

    # Pinning or changing revision misses cache.
    monkeypatch.setenv("GEN_REVISION", "rev-a")
    r4 = llm.complete("open-gen", "sys", "usr", effort="low", max_tokens=64)
    assert r4["cached"] is False and len(calls) == 3
    monkeypatch.setenv("GEN_REVISION", "rev-b")
    r5 = llm.complete("open-gen", "sys", "usr", effort="low", max_tokens=64)
    assert r5["cached"] is False and len(calls) == 4


def test_openai_compatible_handles_incomplete_read_bad_envelopes_and_empty_verdict(tmp_path, monkeypatch):
    monkeypatch.setenv("GENERATOR_MODEL", "open-gen")
    monkeypatch.setenv("JUDGE_MODEL", "open-judge")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")

    assert transient(http.client.IncompleteRead(b"partial"))

    class RawResp:
        def __init__(self, payload: bytes | Exception) -> None:
            self._payload = payload

        def read(self, n: int = -1) -> bytes:
            if isinstance(self._payload, Exception):
                raise self._payload
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    next_payload: list[bytes | Exception] = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: RawResp(next_payload.pop(0)))
    llm = LLM(cache_dir=tmp_path)

    # Truncated HTTP body propagates as IncompleteRead (transient) and is not cached.
    next_payload.append(http.client.IncompleteRead(b'{"choices":'))
    with pytest.raises(http.client.IncompleteRead):
        llm.complete("open-gen", "sys", "q", effort="low", max_tokens=64)

    # HTML proxy page and malformed JSON envelopes are wrapped as LLMError and not cached.
    for bad in (b"<html><body>502 Bad Gateway</body></html>", b"[]", b'{"choices": []}',
                json.dumps({"choices": [{"finish_reason": "stop", "message": "not-a-dict"}]}).encode()):
        next_payload.append(bad)
        with pytest.raises(LLMError):
            llm.complete("open-gen", "sys", "q", effort="low", max_tokens=64)

    # Empty {} or wrong-typed judge verdict is rejected before caching and preserves token usage.
    for bad_verdict in ("{}", json.dumps({"correct": "yes", "reason": "ok"})):
        next_payload.append(json.dumps({
            "model": "open-judge",
            "choices": [{"finish_reason": "stop", "message": {"content": bad_verdict}}],
            "usage": {"prompt_tokens": 55, "completion_tokens": 7},
        }).encode())
        with pytest.raises(LLMError) as raised:
            llm.complete("open-judge", "sys", "q", effort="high", max_tokens=64, schema=VERDICT)
        assert raised.value.input_tokens == 55 and raised.value.output_tokens == 7

    assert not list(tmp_path.iterdir())


def test_router_with_one_label_routes_everything_to_it():
    # a smoke run's few training questions can all share one label; logistic regression can't fit that
    from router import Router
    assert Router(0.5).fit(["a?", "b?"], ["light", "light"]).route(["c?", "d?"]) == ["light", "light"]


def test_empty_openai_compatible_reply_raises_and_is_not_cached(tmp_path, monkeypatch):
    # an empty reply (e.g. a refusal or a blank follow-up rewrite) must fail and be retried, not replayed
    import io
    monkeypatch.setenv("GENERATOR_MODEL", "open-gen")
    monkeypatch.setenv("JUDGE_MODEL", "open-judge")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("JUDGE_OPENAI_BASE_URL", raising=False)
    body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "  "}}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 0}}).encode()

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: Resp(body))
    with pytest.raises(LLMError, match="empty response"):
        LLM(cache_dir=tmp_path).complete("open-gen", "sys", "usr", effort="low", max_tokens=16)
    assert not list(tmp_path.glob("*.json"))


def test_effort_comes_from_the_environment_and_rejects_unknown_levels():
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = "import rag.models as m; print(m.GENERATOR_EFFORT, m.JUDGE_EFFORT)"

    def run(**env):
        clean = {k: v for k, v in os.environ.items() if k not in ("GENERATOR_EFFORT", "JUDGE_EFFORT")}
        return subprocess.run([sys.executable, "-c", code], cwd=root, env={**clean, **env}, capture_output=True, text=True)

    assert run().stdout.split() == ["low", "high"]
    assert run(GENERATOR_EFFORT="medium", JUDGE_EFFORT="xhigh").stdout.split() == ["medium", "xhigh"]
    bad = run(JUDGE_EFFORT="extreme")
    assert bad.returncode != 0 and "JUDGE_EFFORT must be one of" in bad.stderr


def test_blank_cache_entry_is_called_again(tmp_path):
    client = FakeClient(text="4")
    llm = LLM(client, tmp_path)
    answer(llm, "What is 2 + 2?", None, [])
    [entry] = tmp_path.iterdir()
    entry.write_text(json.dumps({**json.loads(entry.read_text()), "text": ""}))  # as cached before blanks were rejected
    again = answer(llm, "What is 2 + 2?", None, [])
    assert len(client.calls) == 2 and not again["cached"] and again["text"] == "4"
