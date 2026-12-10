"""Embedder, reranker and model client, each with a deterministic fake for tests and offline runs."""
import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .ingest import ROOT, words
from .store import DIM

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATOR = os.environ.get("GENERATOR_MODEL", "test-generator")
JUDGE = os.environ.get("JUDGE_MODEL", "test-judge")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Set per run for an effort sweep; effort is part of the cache key, so each level gets its own cached calls.
GENERATOR_EFFORT = os.environ.get("GENERATOR_EFFORT", "").strip() or "low"
JUDGE_EFFORT = os.environ.get("JUDGE_EFFORT", "").strip() or "high"
for _name, _value in (("GENERATOR_EFFORT", GENERATOR_EFFORT), ("JUDGE_EFFORT", JUDGE_EFFORT)):
    if _value not in EFFORTS:
        raise ValueError(f"{_name} must be one of {', '.join(EFFORTS)}, not {_value!r}")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge v1.5 query instruction


class Embedder:
    name = EMBED_MODEL

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        texts = [QUERY_PREFIX + t for t in texts] if query else texts
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def count(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"])


class FakeEmbedder:
    """Hashed bag of words, unit length. Lexical, not semantic: enough to exercise the pipeline."""

    name = "fake-hashing"

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), DIM), np.float32)
        for row, text in zip(out, texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                row[int(hashlib.blake2b(token.encode(), digest_size=4).hexdigest(), 16) % DIM] += 1
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out

    count = staticmethod(words)


class Reranker:
    """Cross-encoder relevance scores for (query, chunk) pairs."""

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(RERANK_MODEL)

    def rerank(self, query: str, chunks: list[dict]) -> list[dict]:
        if not chunks:
            return []
        scores = self.model.predict([(query, c["content"]) for c in chunks], convert_to_numpy=True)
        return [chunks[i] for i in np.argsort(-np.asarray(scores), kind="stable")]


class FakeReranker:
    """Orders chunks by how many distinct query words they contain; ties keep retrieval order."""

    def rerank(self, query: str, chunks: list[dict]) -> list[dict]:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        overlap = [len(terms & set(re.findall(r"[a-z0-9]+", c["content"].lower()))) for c in chunks]
        return [chunks[i] for i in sorted(range(len(chunks)), key=lambda i: -overlap[i])]


MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # far above any max_tokens reply; guards against a misbehaving endpoint


class LLMError(RuntimeError):
    """A response that can't be used: refused, cut off at max_tokens, stopped for another reason, or not the
    JSON its schema asked for. Carries the tokens it still cost."""

    def __init__(self, message: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__(message)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


def transient(error: Exception) -> bool:
    """Worth an error row and a retry on the next run: timeouts, rate limits, overload. A 400, 401 or 404
    means a bad key, model or request, and every call would fail the same way."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 409, 429) or error.code >= 500
    if isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead)):
        return True
    import anthropic
    from google.genai import errors as gemini_errors
    if isinstance(error, anthropic.APIConnectionError):
        return True
    if isinstance(error, gemini_errors.APIError):
        if error.code == 429 and "PerDay" in str(error):
            return False  # a daily quota: every call fails until it resets, so stop and rerun later from the cache
        return error.code in (408, 409, 429) or error.code >= 500
    return isinstance(error, anthropic.APIStatusError) and (error.status_code in (408, 409, 429) or error.status_code >= 500)


def _normalize_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme and parsed.netloc:
        return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", ""))
    return url.strip().rstrip("/")


def openai_base_url(model: str | None = None) -> str:
    """Base URL for an OpenAI-compatible server, allowing a separate judge server via JUDGE_OPENAI_BASE_URL."""
    judge_model = os.environ.get("JUDGE_MODEL", "").strip()
    judge_url = os.environ.get("JUDGE_OPENAI_BASE_URL", "").strip()
    if model and judge_model and model == judge_model and judge_url:
        return _normalize_url(judge_url)
    raw = os.environ.get("OPENAI_BASE_URL", "").strip()
    return _normalize_url(raw) if raw else ""


def model_revision(model: str) -> str:
    """Configured model revision (e.g. Hugging Face commit SHA) for cache separation, if any."""
    judge_model = os.environ.get("JUDGE_MODEL", "").strip()
    gen_model = os.environ.get("GENERATOR_MODEL", "").strip() or os.environ.get("GEN_MODEL", "").strip()
    if model and judge_model and model == judge_model:
        if rev := os.environ.get("JUDGE_REVISION", "").strip():
            return rev
    if model and gen_model and model == gen_model:
        if rev := os.environ.get("GEN_REVISION", "").strip():
            return rev
    return os.environ.get("MODEL_REVISION", "").strip()


_SCHEMA_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def _validate_schema(value, schema: dict, path: str = "$") -> str | None:
    """Minimal JSON-schema check for structured outputs (type, required, properties, additionalProperties)."""
    if (expected := schema.get("type")) in _SCHEMA_TYPES and not _SCHEMA_TYPES[expected](value):
        return f"{path}: expected {expected}, got {type(value).__name__}"
    if isinstance(value, dict):
        for key in schema.get("required", ()):
            if key not in value:
                return f"{path}: missing required key {key!r}"
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(props)
            if extra:
                return f"{path}: unexpected keys {sorted(extra)}"
        for key, sub in props.items():
            if key in value and isinstance(sub, dict):
                if err := _validate_schema(value[key], sub, f"{path}.{key}"):
                    return err
    return None


def backend_info(model: str) -> dict:
    """Backend identifier for provenance records."""
    if base_url := openai_base_url(model):
        host = urllib.parse.urlparse(base_url).netloc or base_url
        return {"type": "openai-compatible", "host": host}
    return {"type": "gemini" if model.startswith("gemini") else "anthropic"}


class LLM:
    """Model calls cached on disk by a hash of the full request, so reruns are free and repeatable.

    When OPENAI_BASE_URL is set, requests go to that OpenAI-compatible server via urllib.request.
    Otherwise model IDs starting with "gemini" go to the Gemini API (GEMINI_API_KEY), and all others
    to the Anthropic API. Sampling parameters use the configured models' defaults; `effort` is
    Anthropic's effort setting or Gemini's thinking level (dropped on OpenAI-compatible servers, kept
    in the cache key). Only complete responses (end_turn / STOP / stop) are cached; anything else
    raises LLMError and is retried next run.
    """

    def __init__(self, client=None, cache_dir: Path = ROOT / ".cache" / "llm", gemini=None) -> None:
        if client is None and gemini is None:
            if not all(os.environ.get(name, "").strip() for name in ("GENERATOR_MODEL", "JUDGE_MODEL")):
                raise ValueError("Set GENERATOR_MODEL and JUDGE_MODEL before making real model calls")
        self.client, self.gemini, self.cache_dir = client, gemini, cache_dir  # created on first use

    def complete(self, model: str, system: str, prompt: str, effort: str, max_tokens: int,
                 schema: dict | None = None) -> dict:
        base_url = openai_base_url(model) if self.client is None and self.gemini is None else ""
        if base_url:
            provider = "openai-compatible"
            request = {"provider": provider, "model": model, "max_tokens": max_tokens, "system": system,
                       "prompt": prompt, "effort": effort, "schema": schema}
            cache_key = {**request, "endpoint": base_url, "revision": model_revision(model)}
        elif model.startswith("gemini"):
            provider = "gemini"
            request = {"provider": provider, "model": model, "max_tokens": max_tokens, "system": system,
                       "prompt": prompt, "effort": effort, "schema": schema}
            cache_key = request
        else:
            provider = "anthropic"
            output_config: dict = {"effort": effort}
            if schema:
                output_config["format"] = {"type": "json_schema", "schema": schema}
            request = {"model": model, "max_tokens": max_tokens, "system": system,
                       "messages": [{"role": "user", "content": prompt}], "output_config": output_config}
            cache_key = {"provider": provider, **request}
        path = self.cache_dir / f"{hashlib.sha256(json.dumps(cache_key, sort_keys=True).encode()).hexdigest()}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("text", "").strip():  # a blank entry predates the empty-reply check: call again
                return {**cached, "cached": True}
        start = time.perf_counter()
        if provider == "openai-compatible":
            result = self._openai_compatible(request, base_url)
        elif provider == "gemini":
            result = self._gemini(request)
        else:
            result = self._anthropic(request)
        if not result["text"].strip():  # an empty reply is unusable; raising keeps it out of the cache so a rerun retries
            raise LLMError(f"{model} returned an empty response", result["input_tokens"], result["output_tokens"])
        if schema:
            try:
                parsed = json.loads(result["text"])
            except json.JSONDecodeError as e:
                raise LLMError(f"{model} returned invalid JSON: {e}", result["input_tokens"], result["output_tokens"]) from e
            if err := _validate_schema(parsed, schema):
                raise LLMError(f"{model} violated JSON schema ({err})", result["input_tokens"], result["output_tokens"])
        result["latency_s"] = round(time.perf_counter() - start, 3)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as f:
            f.write(json.dumps(result))
        os.replace(f.name, path)  # atomic: an interrupted run never leaves a half-written entry
        return {**result, "cached": False}

    def _openai_compatible(self, request: dict, base_url: str) -> dict:
        body: dict = {
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "messages": [
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": request["prompt"]},
            ],
        }
        if request["schema"]:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": request["schema"], "strict": True},
            }
        headers = {"Content-Type": "application/json"}
        if api_key := os.environ.get("OPENAI_API_KEY", "").strip():
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(f"{base_url}/chat/completions",
                                     data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LLMError(f"{request['model']} response exceeded {MAX_RESPONSE_BYTES} bytes")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise LLMError(f"{request['model']} returned invalid response body: {e}") from e
        if not isinstance(data, dict):
            raise LLMError(f"{request['model']} returned non-object response envelope: {type(data).__name__}")
        usage = data.get("usage")
        if usage is None:
            usage = {}
        elif not isinstance(usage, dict):
            raise LLMError(f"{request['model']} returned invalid usage envelope")
        try:
            tokens = (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
        except (TypeError, ValueError) as e:
            raise LLMError(f"{request['model']} returned invalid token counts: {e}") from e
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMError(f"{request['model']} returned invalid choices envelope", *tokens)
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason != "stop":
            raise LLMError(f"{request['model']} stopped with {finish_reason}", *tokens)
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LLMError(f"{request['model']} returned invalid message envelope", *tokens)
        content = message.get("content")
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        else:
            raise LLMError(f"{request['model']} returned non-string message content", *tokens)
        if not text.strip():  # a refusal or empty reply is unusable; raising keeps it out of the cache so a rerun retries
            raise LLMError(f"{request['model']} returned an empty response", *tokens)
        model_name = data.get("model")
        return {"text": text, "model": model_name if isinstance(model_name, str) and model_name else request["model"],
                "input_tokens": tokens[0], "output_tokens": tokens[1]}

    def _anthropic(self, request: dict) -> dict:
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic(timeout=600.0, max_retries=2)  # judge calls can run for minutes
        response = self.client.messages.create(**request)
        usage = response.usage.input_tokens, response.usage.output_tokens
        if response.stop_reason != "end_turn":
            raise LLMError(f"{request['model']} stopped with {response.stop_reason}: "
                           f"{getattr(response, 'stop_details', None)}", *usage)
        return {"text": next((b.text for b in response.content if b.type == "text"), ""), "model": response.model,
                "input_tokens": usage[0], "output_tokens": usage[1]}

    def _gemini(self, request: dict) -> dict:
        from google.genai import types
        if self.gemini is None:
            from google import genai
            retry = types.HttpRetryOptions(attempts=6, initial_delay=2.0, max_delay=60.0,
                                           http_status_codes=[408, 429, 500, 502, 503, 504])
            self.gemini = genai.Client(http_options=types.HttpOptions(timeout=600_000, retry_options=retry))
        config = types.GenerateContentConfig(
            system_instruction=request["system"], max_output_tokens=request["max_tokens"],
            thinking_config=types.ThinkingConfig(thinking_level=request["effort"].upper()),
            **({"response_mime_type": "application/json", "response_json_schema": request["schema"]}
               if request["schema"] else {}))
        response = self.gemini.models.generate_content(model=request["model"], contents=request["prompt"], config=config)
        meta = response.usage_metadata
        # Thinking tokens are billed as output.
        usage = (meta.prompt_token_count or 0, (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0))
        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.finish_reason != types.FinishReason.STOP:
            reason = candidate.finish_reason if candidate else getattr(response.prompt_feedback, "block_reason", None)
            raise LLMError(f"{request['model']} stopped with {reason}", *usage)
        return {"text": response.text or "", "model": response.model_version or request["model"],
                "input_tokens": usage[0], "output_tokens": usage[1]}
