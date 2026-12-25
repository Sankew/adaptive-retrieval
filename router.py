"""Adaptive retrieval: answer with no retrieval, light retrieval or deep retrieval, and learn which.

    uv run --group models python router.py label        # run every route on every question, judge, label
    uv run python router.py evaluate                    # train on train, compare systems on test
    uv run python router.py spotcheck                   # sample labels to check by hand
    uv run python router.py spotcheck --sheet results/spotcheck.csv   # score the checked sheet
    uv run --group models python router.py retrieval    # light vs deep retrieval only, no model calls
"""
import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np

from rag import store
from rag.answer import ABSTAIN, answer, judge, rewrite
from rag.ingest import ROOT
from rag.models import (EMBED_MODEL, GENERATOR, GENERATOR_EFFORT, JUDGE, JUDGE_EFFORT, LLM, LLMError, backend_info,
                        openai_base_url, transient)

ROUTES = ("none", "light", "deep")  # cheapest first
THRESHOLDS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CURVE_THRESHOLDS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LIGHT_K, DEEP_CANDIDATES, DEEP_K = 3, 30, 10
PRICE_IN = float(os.environ.get("GENERATOR_INPUT_USD_PER_MILLION", "0.10"))
PRICE_OUT = float(os.environ.get("GENERATOR_OUTPUT_USD_PER_MILLION", "0.50"))
RESULTS = ROOT / "results"


def labels_path(fake: bool, results_dir: Path | None = None) -> Path:
    """Labels from fake retrieval are kept apart: the model calls are real, but they aren't results."""
    return (results_dir or RESULTS) / ("labels_fake.jsonl" if fake else "labels.jsonl")


def questions(limit: int | None = None) -> list[dict]:
    all_q = [json.loads(line) for line in (ROOT / "eval" / "p3.jsonl").read_text(encoding="utf-8").splitlines()]
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if limit is None or limit >= len(all_q):
        return all_q
    if limit <= 1:
        return all_q[:limit]
    train_q = [q for q in all_q if q["split"] == "train"]
    test_q = [q for q in all_q if q["split"] == "test"]
    n_test = max(1, round(limit * 0.3))
    n_train = max(1, limit - n_test)
    return train_q[:n_train] + test_q[:n_test]


def price_rates() -> tuple[float, float] | None:
    """Configured USD-per-million rates, or None when price env vars are not explicitly set."""
    p_in = os.environ.get("GENERATOR_INPUT_USD_PER_MILLION", "").strip()
    p_out = os.environ.get("GENERATOR_OUTPUT_USD_PER_MILLION", "").strip()
    if p_in and p_out:
        return float(p_in), float(p_out)
    return None


def usd(input_tokens: int, output_tokens: int) -> float | None:
    if rates := price_rates():
        return (input_tokens * rates[0] + output_tokens * rates[1]) / 1e6
    if openai_base_url():
        return None
    return (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1e6


def cost_definition() -> dict:
    """Describe how cost is measured in the current run."""
    if rates := price_rates():
        return {
            "primary": "usd_per_1k",
            "rates_usd_per_million": {"input": rates[0], "output": rates[1]},
            "description": "USD per 1,000 questions from configured input/output rates, plus prompt+generated tokens and generation wall time (GPU-seconds) per 1,000 questions, including applicable follow-up rewrites.",
        }
    return {
        "primary": "tokens_per_1k_and_gpu_s_per_1k",
        "description": "No price env vars set; dollars omitted. Cost is reported as prompt+generated tokens per 1,000 questions and GPU-seconds (generation + applicable rewrite wall time) per 1,000 questions.",
    }


def provenance(fake: bool) -> dict:
    """Run metadata recorded in every scorer output file."""
    gen_model = os.environ.get("GENERATOR_MODEL", GENERATOR)
    judge_model = os.environ.get("JUDGE_MODEL", JUDGE)
    gen_backend = backend_info(gen_model)
    judge_backend = backend_info(judge_model)
    backend = gen_backend if gen_backend == judge_backend else {"generator": gen_backend, "judge": judge_backend}
    corpus_fp = hashlib.sha256((ROOT / "corpus" / "manifest.jsonl").read_bytes()).hexdigest()
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    meta: dict = {
        "generator_model": gen_model,
        "judge_model": judge_model,
        "generator_effort": GENERATOR_EFFORT,
        "judge_effort": JUDGE_EFFORT,
        "backend": backend,
        "embedder": "fake-hashing" if fake else EMBED_MODEL,
        "corpus_fingerprint": corpus_fp,
        "k": {"light": LIGHT_K, "deep_candidates": DEEP_CANDIDATES, "deep": DEEP_K},
        "git_commit": git_commit,
    }
    if gpu := os.environ.get("GPU_NAME", "").strip():
        meta["gpu_name"] = gpu
    return meta


def standalone(llm: LLM, q: dict) -> tuple[str, dict | None]:
    """Follow-ups are rewritten into a standalone question before routing or retrieval."""
    if not q["history"]:
        return q["question"], None
    call = rewrite(llm, q["question"], q["history"])
    return call["text"].strip(), call


def run_route(route: str, q: dict, query: str, conn, embedder, reranker, llm: LLM) -> dict:
    """Answer one question on one route. Retrieval (embedding, search, rerank) is timed here as local_ms;
    llm_s is the model's latency, recorded on the first real call and kept in the cache. A refused or
    truncated answer is a failed route: it still costs, and it's marked `failed`."""
    start = time.perf_counter()
    if route == "none":
        chunks = None
    elif route == "light":
        chunks = store.search(conn, embedder.embed([query], query=True)[0], LIGHT_K)
    else:
        candidates = store.search(conn, embedder.embed([query], query=True)[0], DEEP_CANDIDATES)
        chunks = reranker.rerank(query, candidates)[:DEEP_K]
    out = {"local_ms": (time.perf_counter() - start) * 1000, "chunks": [f"{c['document_id']}:{c['section']}" for c in chunks or []]}
    llm_start = time.perf_counter()
    try:
        result = answer(llm, q["question"], chunks, q["history"])
    except LLMError as e:  # a truncated or refused generation still took GPU time: count it
        return out | {"text": "", "input_tokens": e.input_tokens, "output_tokens": e.output_tokens,
                      "usd": usd(e.input_tokens, e.output_tokens),
                      "llm_s": round(time.perf_counter() - llm_start, 3), "failed": str(e)}
    return out | {"text": result["text"], "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"],
                  "usd": usd(result["input_tokens"], result["output_tokens"]),
                  "llm_s": result.get("latency_s")}


def grade(llm: LLM, q: dict, result: dict) -> dict:
    """The judge's verdict, except where the rubric leaves nothing to judge: no usable answer is wrong, and the
    exact abstention sentence is right only for an unanswerable question."""
    if "failed" in result or not result["text"].strip():  # empty: wrong, not an abstention
        return {"correct": False, "reason": "no usable answer"}
    if result["text"].strip() == ABSTAIN:
        return {"correct": q["type"] == "unanswerable", "reason": "exact abstention, graded by rule"}
    return judge(llm, q["question"], q["reference_answer"], result["text"], q["history"])


def environment(fake: bool) -> dict:
    """Where latency was measured: local_ms depends on the machine and on MPS vs CPU."""
    env = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
           "fake_models": fake}
    try:
        import torch
        env["torch"] = torch.__version__
        env["device"] = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        env["device"] = "none (fake models)"
    return env


def label(fake: bool, reindex: bool = False, limit: int | None = None,
          results_dir: Path | None = None) -> None:
    """Cheapest route in route order (none < light < deep) the judge marks correct. If none is, the label
    is deep and `all_failed` is set.

    A question whose rewrite or judging fails on a transient API error (or an unusable judge response) is
    written as an error row, left out of evaluation and retried next run. A bad key or model stops the run.
    """
    import anthropic
    from google.genai import errors as gemini_errors

    from rag.models import Embedder, FakeEmbedder, FakeReranker, Reranker
    from rag.pipeline import ensure_index
    embedder, reranker = (FakeEmbedder(), FakeReranker()) if fake else (Embedder(), Reranker())
    conn = store.connect()
    ensure_index(conn, embedder, reindex)
    llm = LLM()
    out_dir = results_dir or RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    path = labels_path(fake, out_dir)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w") as out:
        for idx, q in enumerate(questions() if limit is None else questions(limit)):
            row = {"id": q["id"], "type": q["type"], "split": q["split"], "group": q["group"]}
            if idx == 0:
                row["cold_start"] = True
            try:
                query, rewrite_call = standalone(llm, q)
                row |= {"query": query, "routes": {},
                        "rewrite_input_tokens": rewrite_call["input_tokens"] if rewrite_call else 0,
                        "rewrite_output_tokens": rewrite_call["output_tokens"] if rewrite_call else 0,
                        "rewrite_usd": usd(rewrite_call["input_tokens"], rewrite_call["output_tokens"]) if rewrite_call else (0.0 if price_rates() or not openai_base_url() else None),
                        "rewrite_s": rewrite_call.get("latency_s") if rewrite_call else 0.0}
                for route in ROUTES:
                    result = run_route(route, q, query, conn, embedder, reranker, llm)
                    verdict = grade(llm, q, result)
                    row["routes"][route] = {**result, "correct": verdict["correct"], "reason": verdict["reason"]}
            except (LLMError, anthropic.APIError, gemini_errors.APIError, urllib.error.URLError,
                    TimeoutError, ConnectionError, http.client.IncompleteRead) as e:
                if not (isinstance(e, LLMError) or transient(e)):
                    raise
                out.write(json.dumps({**row, "error": f"{type(e).__name__}: {e}"}) + "\n")
                print(q["id"], "error:", e, flush=True)
                continue
            correct = [r for r in ROUTES if row["routes"][r]["correct"]]
            row["label"], row["all_failed"] = (correct[0], False) if correct else ("deep", True)
            out.write(json.dumps(row) + "\n")
            print(q["id"], row["label"], "(all failed)" if row["all_failed"] else "", flush=True)
    os.replace(partial, path)  # a crashed run leaves the previous labels in place
    # Written with the labels, so a crashed run also leaves the previous labels' environment in place.
    (out_dir / ("env_fake.json" if fake else "env.json")).write_text(
        json.dumps(environment(fake) | {"meta": provenance(fake)}, indent=2) + "\n")


class Router:
    """TF-IDF + logistic regression over the standalone question. Below `threshold`, fall back to deep."""

    def __init__(self, threshold: float) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        self.model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                                   LogisticRegression(max_iter=2000, class_weight="balanced"))
        self.threshold = threshold
        self.only_label: str | None = None

    def fit(self, texts: list[str], labels: list[str]) -> "Router":
        # Logistic regression needs two classes; a small sample (e.g. a smoke run) can have one.
        self.only_label = labels[0] if len(set(labels)) == 1 else None
        if self.only_label is None:
            self.model.fit(texts, labels)
        return self

    def route(self, texts: list[str]) -> list[str]:
        if self.only_label is not None:
            return [self.only_label] * len(texts)
        probs = self.model.predict_proba(texts)
        classes = self.model.classes_
        return [classes[p.argmax()] if p.max() >= self.threshold else "deep" for p in probs]


def group_bootstrap(rows: list[dict], values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, list[float]]:
    """Mean and a 95% interval from resampling whole groups: a template's paraphrases, or a conversation
    with the templates it restates, are correlated and move together."""
    by_group: dict[str, list[float]] = {}
    for r, v in zip(rows, values, strict=True):
        by_group.setdefault(r["group"], []).append(v)
    sums = np.array([sum(v) for v in by_group.values()])
    counts = np.array([len(v) for v in by_group.values()])
    picks = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return (round(float(sums.sum() / counts.sum()), 3),
            [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)])


def _row_usd(r: dict, c: str, paid: bool, rates: tuple[float, float]) -> float:
    route = r["routes"][c]
    if "input_tokens" in route:
        in_tok = route["input_tokens"] + (r.get("rewrite_input_tokens", 0) if paid else 0)
        out_tok = route["output_tokens"] + (r.get("rewrite_output_tokens", 0) if paid else 0)
        return (in_tok * rates[0] + out_tok * rates[1]) / 1e6
    return (route.get("usd") or 0.0) + ((r.get("rewrite_usd") or 0.0) if paid else 0.0)


def _row_cost(r: dict, c: str, paid: bool, rates: tuple[float, float] | None, has_tokens: bool) -> float:
    """Scalar cost for comparing thresholds: USD when price env vars are set, else total tokens (or usd fallback)."""
    if rates is not None:
        return _row_usd(r, c, paid, rates)
    if has_tokens:
        route = r["routes"][c]
        return float(route.get("input_tokens", 0) + route.get("output_tokens", 0)
                     + ((r.get("rewrite_input_tokens", 0) + r.get("rewrite_output_tokens", 0)) if paid else 0))
    return float((r["routes"][c].get("usd") or 0.0) + ((r.get("rewrite_usd") or 0.0) if paid else 0.0))


def score(rows: list[dict], choice: list[str], charge_rewrite: bool) -> dict:
    """Accuracy, cost and latency when each question is answered on the chosen route. The follow-up rewrite
    is charged when the route retrieves, and always for the router, which routes on the rewritten question."""
    correct = [float(r["routes"][c]["correct"]) for r, c in zip(rows, choice, strict=True)]
    charged = [charge_rewrite or c != "none" for c in choice]
    prompt_tokens = sum(r["routes"][c].get("input_tokens", 0) + (r.get("rewrite_input_tokens", 0) if paid else 0)
                        for r, c, paid in zip(rows, choice, charged))
    generated_tokens = sum(r["routes"][c].get("output_tokens", 0) + (r.get("rewrite_output_tokens", 0) if paid else 0)
                           for r, c, paid in zip(rows, choice, charged))
    gpu_s = sum((r["routes"][c].get("llm_s") or 0.0) + ((r.get("rewrite_s") or 0.0) if paid else 0.0)
                for r, c, paid in zip(rows, choice, charged))
    has_cold_flag = any(r.get("cold_start") for r in rows)
    warm_local = [r["routes"][c]["local_ms"] for i, (r, c) in enumerate(zip(rows, choice, strict=True))
                  if ((not r.get("cold_start")) if has_cold_flag else (i > 0 or len(rows) == 1))]
    if not warm_local:
        warm_local = [r["routes"][c]["local_ms"] for r, c in zip(rows, choice, strict=True)]
    llm = [r["routes"][c]["llm_s"] + ((r.get("rewrite_s") or 0.0) if paid else 0.0)
           for r, c, paid in zip(rows, choice, charged) if r["routes"][c].get("llm_s") is not None]
    e2e = [r["routes"][c]["local_ms"] / 1000.0 + ((r.get("rewrite_s") or 0.0) if paid else 0.0) + r["routes"][c]["llm_s"]
           for r, c, paid in zip(rows, choice, charged) if r["routes"][c].get("llm_s") is not None]
    accuracy, ci = group_bootstrap(rows, correct)
    out = {
        "accuracy": accuracy,
        "ci95": ci,
        "correct": int(sum(correct)),
        "n": len(correct),
        "tokens_per_1k": round(1000 * (prompt_tokens + generated_tokens) / len(rows), 1),
        "prompt_tokens_per_1k": round(1000 * prompt_tokens / len(rows), 1),
        "generated_tokens_per_1k": round(1000 * generated_tokens / len(rows), 1),
        "gpu_s_per_1k": round(1000 * gpu_s / len(rows), 2),
        "routes": dict(Counter(choice)),
        "local_ms_p50": round(float(np.percentile(warm_local, 50)), 1),
        "local_ms_p95": round(float(np.percentile(warm_local, 95)), 1),
        "llm_s_p50": round(float(np.percentile(llm, 50)), 2) if llm else None,
        "llm_s_p95": round(float(np.percentile(llm, 95)), 2) if llm else None,
        "e2e_s_p50": round(float(np.percentile(e2e, 50)), 3) if e2e else None,
        "e2e_s_p95": round(float(np.percentile(e2e, 95)), 3) if e2e else None,
    }
    if rates := price_rates():
        cost = sum(_row_usd(r, c, paid, rates) for r, c, paid in zip(rows, choice, charged))
        out["usd_per_1k"] = round(1000 * cost / len(rows), 4)
    return out


def paired_delta(rows: list[dict], a: list[str], b: list[str]) -> dict:
    """Accuracy of choice b minus choice a on the same questions, with a group-bootstrap interval."""
    diffs = [float(r["routes"][y]["correct"]) - float(r["routes"][x]["correct"]) for r, x, y in zip(rows, a, b, strict=True)]
    delta, ci = group_bootstrap(rows, diffs)
    return {"delta": delta, "ci95": ci}


def compare(rows: list[dict], routed: list[str]) -> dict:
    """Baselines, router and oracle on the same questions. The oracle selects each question's label: the
    first correct route in route order (none < light < deep), or deep when every route fails."""
    n = len(rows)
    baselines = {"never retrieve": ["none"] * n, "always light": ["light"] * n, "always deep": ["deep"] * n}
    oracle = [r["label"] for r in rows]
    return {"systems": {name: score(rows, choice, charge_rewrite=False) for name, choice in baselines.items()}
            | {"router": score(rows, routed, charge_rewrite=True), "oracle": score(rows, oracle, charge_rewrite=False)},
            "router_minus_baseline": {name: paired_delta(rows, choice, routed) for name, choice in baselines.items()}}


def choose_threshold(train: list[dict], candidates: tuple[float, ...] = THRESHOLDS, folds: int = 5) -> tuple[float, dict]:
    """Choose the lowest-cost confidence threshold whose GroupKFold CV accuracy on train is within 1 point
    (0.01) of always-deep CV accuracy."""
    from sklearn.model_selection import GroupKFold

    groups = [r["group"] for r in train]
    n_splits = min(folds, len(set(groups)))
    if n_splits < 2 or len({r["label"] for r in train}) < 2:
        return 0.5, {"method": "fallback", "folds": n_splits, "reason": "insufficient groups or classes"}
    oof: dict[float, list[str]] = {t: ["deep"] * len(train) for t in candidates}
    splitter = GroupKFold(n_splits=n_splits)
    indices = np.arange(len(train))
    for tr_idx, va_idx in splitter.split(indices, groups=groups):
        tr_labels = [train[i]["label"] for i in tr_idx]
        if len(set(tr_labels)) < 2:  # Router.fit routes everything to the one label; score the fold the same way
            for t in candidates:
                for idx in va_idx:
                    oof[t][idx] = tr_labels[0]
            continue
        clf = Router(0.0).fit([train[i]["query"] for i in tr_idx], tr_labels)
        probs = clf.model.predict_proba([train[i]["query"] for i in va_idx])
        classes = clf.model.classes_
        for t in candidates:
            for idx, p in zip(va_idx, probs, strict=True):
                oof[t][idx] = classes[p.argmax()] if p.max() >= t else "deep"
    rates = price_rates()
    has_tokens = any("input_tokens" in r["routes"]["deep"] for r in train)
    deep_acc = statistics.fmean(float(r["routes"]["deep"]["correct"]) for r in train)
    cv = {}
    for t in candidates:
        acc = statistics.fmean(float(r["routes"][c]["correct"]) for r, c in zip(train, oof[t], strict=True))
        cost = statistics.fmean(_row_cost(r, c, True, rates, has_tokens) for r, c in zip(train, oof[t], strict=True))
        cv[t] = {"accuracy": acc, "cost": cost}
    eligible = [t for t in candidates if cv[t]["accuracy"] >= deep_acc - 0.01]
    chosen = (min(eligible, key=lambda t: (cv[t]["cost"], -cv[t]["accuracy"], t))
              if eligible else max(candidates, key=lambda t: (cv[t]["accuracy"], -cv[t]["cost"])))
    return chosen, {
        "method": "group_kfold",
        "folds": n_splits,
        "always_deep_cv_accuracy": round(deep_acc, 3),
        "tolerance": 0.01,
        "cv_curve": {str(t): {"accuracy": round(v["accuracy"], 3), "cost": round(v["cost"], 4)} for t, v in cv.items()},
    }


def router_accuracy(rows: list[dict], routed: list[str], train: list[dict] | None = None) -> dict:
    """How often the router picks the label, with group-bootstrap 95% CIs and a majority-class baseline.
    Questions every route fails are left out: their `deep` label is arbitrary, and the low-confidence
    fallback is also `deep`."""
    scored = [(p, r) for p, r in zip(routed, rows, strict=True) if not r["all_failed"]]
    light_deep = [(p, r) for p, r in scored if r["label"] in ("light", "deep")]
    by_type: dict[str, list[bool]] = {}
    for p, r in scored:
        by_type.setdefault(r["type"], []).append(p == r["label"])
    overall, overall_ci = (group_bootstrap([r for _, r in scored], [float(p == r["label"]) for p, r in scored])
                           if scored else (None, None))
    lvd, lvd_ci = (group_bootstrap([r for _, r in light_deep], [float(p == r["label"]) for p, r in light_deep])
                   if light_deep else (None, None))
    maj_source = [r for r in (train or []) if not r["all_failed"]] or [r for _, r in scored]
    if scored and maj_source:
        maj_class = Counter(r["label"] for r in maj_source).most_common(1)[0][0]
        maj_acc, maj_ci = group_bootstrap([r for _, r in scored], [float(r["label"] == maj_class) for _, r in scored])
    else:
        maj_class, maj_acc, maj_ci = None, None, None
    return {"overall": overall, "overall_ci95": overall_ci,
            "light_vs_deep": lvd, "light_vs_deep_ci95": lvd_ci,
            "majority_class": maj_class, "majority_baseline": maj_acc, "majority_baseline_ci95": maj_ci,
            "by_type": {t: round(statistics.fmean(v), 3) for t, v in sorted(by_type.items())},
            "questions": len(scored), "all_failed_left_out": len(rows) - len(scored)}


def evaluate(threshold: float | None = None, fake: bool = False, limit: int | None = None,
             results_dir: Path | None = None) -> dict:
    out_dir = results_dir or RESULTS
    path = labels_path(fake, out_dir)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit(f"{path.name} contains duplicate question IDs; rerun label")
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    expected = questions() if limit is None else questions(limit)
    if missing := {q["id"] for q in expected} - {r["id"] for r in rows + errors}:
        raise SystemExit(f"{len(missing)} questions have no row in {path.name}, e.g. {sorted(missing)[:3]}; rerun label")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not test:
        raise SystemExit(f"{path.name} needs labelled questions in both splits")
    if threshold is None:
        threshold, threshold_selection = choose_threshold(train)
    else:
        threshold_selection = {"method": "fixed", "threshold": threshold}
    queries = [r["query"] for r in test]
    router = Router(threshold).fit([r["query"] for r in train], [r["label"] for r in train])
    routed = router.route(queries)
    company = [i for i, r in enumerate(test) if r["type"] != "general"]
    curve = {}  # report-only on test: `threshold` was chosen on train before looking at test results
    for t in CURVE_THRESHOLDS:
        router.threshold = t
        result = score(test, router.route(queries), charge_rewrite=True)
        entry = {"accuracy": result["accuracy"], "tokens_per_1k": result["tokens_per_1k"], "gpu_s_per_1k": result["gpu_s_per_1k"]}
        if "usd_per_1k" in result:
            entry["usd_per_1k"] = result["usd_per_1k"]
        curve[t] = entry
    report = {
        "meta": provenance(fake),
        "cost_definition": cost_definition(),
        "test_questions": len(test),
        "error_rows_skipped": len(errors),
        "label_counts_train": dict(Counter(r["label"] for r in train)),
        "label_counts_test": dict(Counter(r["label"] for r in test)),
        "deep_breakdown_train": {
            "genuine_deep": sum(r["label"] == "deep" and not r["all_failed"] for r in train),
            "all_failed": sum(r["all_failed"] for r in train),
        },
        "all_routes_failed": {"train": sum(r["all_failed"] for r in train), "test": sum(r["all_failed"] for r in test)},
        **compare(test, routed),
        # The retrieval routes are told to answer from documents only, so they fail general-knowledge questions
        # by design. Without them, the comparison is about retrieval depth alone.
        "company_questions_only": compare([test[i] for i in company], [routed[i] for i in company]),
        "router_accuracy": router_accuracy(test, routed, train=train),
        "threshold": threshold,
        "threshold_selection": threshold_selection,
        "threshold_curve": curve,
    }
    env = out_dir / ("env_fake.json" if fake else "env.json")
    if env.exists():
        report["environment"] = json.loads(env.read_text())
    labelled_meta = report.get("environment", {}).get("meta", {})
    for key in ("generator_effort", "judge_effort"):  # the effort the labels were made at, never this shell's
        report["meta"][key] = labelled_meta.get(key)  # None: the labels predate effort settings
    suffix = "_fake" if fake else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"routing{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out_dir / f"misroutes{suffix}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "type", "query", "label", "routed", "routed_correct", "label_correct"])
        for r, p in zip(test, routed):
            if p != r["label"]:
                writer.writerow([r["id"], r["type"], r["query"], r["label"], p,
                                 r["routes"][p]["correct"], r["routes"][r["label"]]["correct"]])
    return report


def retrieval(fake: bool = False, reindex: bool = False, limit: int | None = None,
              results_dir: Path | None = None) -> dict:
    """Light vs deep retrieval with no model calls: how often each returns a chunk from every source
    document. Follow-ups are left out (routing them needs the model's rewrite), as are questions with
    no source."""
    from rag.models import Embedder, FakeEmbedder, FakeReranker, Reranker
    from rag.pipeline import ensure_index
    embedder, reranker = (FakeEmbedder(), FakeReranker()) if fake else (Embedder(), Reranker())
    conn = store.connect()
    ensure_index(conn, embedder, reindex)
    rows = []
    for q in (questions() if limit is None else questions(limit)):
        if not q["sources"] or q["history"]:
            continue
        want = {s["document_id"] for s in q["sources"]}
        candidates = store.search(conn, embedder.embed([q["question"]], query=True)[0], DEEP_CANDIDATES)
        found = {name: float(want <= {c["document_id"] for c in chunks}) for name, chunks in
                 (("light", candidates[:LIGHT_K]), ("deep", reranker.rerank(q["question"], candidates)[:DEEP_K]),
                  ("candidates", candidates))}
        rows.append({"id": q["id"], "type": q["type"], "group": q["group"], **found})
    report = {"meta": provenance(fake), "models": {"embedder": embedder.name, "fake": fake}, "questions": len(rows)}
    for kind in sorted({r["type"] for r in rows}):
        subset = [r for r in rows if r["type"] == kind]
        report[kind] = {"n": len(subset), **{name: dict(zip(("found", "ci95"), group_bootstrap(subset, [r[name] for r in subset])))
                                             for name in ("light", "deep", "candidates")},
                        "deep_only": int(sum(r["deep"] and not r["light"] for r in subset)),
                        "light_only": int(sum(r["light"] and not r["deep"] for r in subset))}
    out_dir = results_dir or RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ("retrieval_fake.json" if fake else "retrieval.json")).write_text(json.dumps(report, indent=2) + "\n")
    return report


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson interval for k successes in n independent samples."""
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(centre - half, 3), round(centre + half, 3)]


def spotcheck(n: int, seed: int, results_dir: Path | None = None) -> Path:
    """A random sample of labelled questions with every route's answer and verdict, to confirm labels by hand.
    Commit the checked sheet: it's the evidence the labels are right."""
    out_dir = results_dir or RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "spotcheck.csv"
    if out.exists() and any(r["label_ok"].strip() for r in csv.DictReader(out.open())):
        raise SystemExit(f"{out} already has hand marks; move it aside to sample a new sheet")
    rows = [r for r in map(json.loads, labels_path(False, out_dir).read_text().splitlines()) if "error" not in r]
    by_id = {q["id"]: q for q in questions()}
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "history", "question", "query", "reference_answer", "label", "all_failed",
                         *(f"{r}_{field}" for r in ROUTES for field in ("answer", "judge")), "label_ok"])
        for r in random.Random(seed).sample(rows, min(n, len(rows))):
            q = by_id[r["id"]]
            history = "\n".join(f"{t['role']}: {t['content']}" for t in q["history"])
            writer.writerow([r["id"], history, q["question"], r["query"], q["reference_answer"], r["label"], r["all_failed"],
                             *(r["routes"][route][field] for route in ROUTES for field in ("text", "correct")), ""])
    print(f"wrote {out}: set label_ok to 1 or 0, then run `python router.py spotcheck --sheet {out}`")
    return out


def spotcheck_score(sheet: Path) -> dict:
    marks = [int(r["label_ok"]) for r in csv.DictReader(sheet.open()) if r["label_ok"].strip() in ("0", "1")]
    report = {"checked": len(marks), "labels_confirmed": sum(marks),
              "ci95": wilson(sum(marks), len(marks)) if marks else None}
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("--fake", action="store_true",
                     help="hashing embedder and word-overlap reranker (still calls the API); writes labels_fake.jsonl")
    lab.add_argument("--reindex", action="store_true", help="replace an index built with a different embedder")
    lab.add_argument("--limit", type=int, default=None, help="label only N questions (balanced across splits) for smoke runs")
    lab.add_argument("--results-dir", type=Path, default=None, help="output directory (default: results/)")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--threshold", type=float, default=None,
                    help="fixed confidence threshold (default: choose via 5-fold GroupKFold on train)")
    ev.add_argument("--fake", action="store_true", help="evaluate labels_fake.jsonl")
    ev.add_argument("--limit", type=int, default=None, help="expect only the first N questions from a smoke label run")
    ev.add_argument("--results-dir", type=Path, default=None, help="results directory (default: results/)")
    spot = sub.add_parser("spotcheck")
    spot.add_argument("--n", type=int, default=40)
    spot.add_argument("--seed", type=int, default=0)
    spot.add_argument("--sheet", type=Path, help="score a checked sheet instead of writing a new one")
    spot.add_argument("--results-dir", type=Path, default=None, help="results directory (default: results/)")
    ret = sub.add_parser("retrieval", help="light vs deep retrieval, no model calls")
    ret.add_argument("--fake", action="store_true", help="hashing embedder and word-overlap reranker")
    ret.add_argument("--reindex", action="store_true", help="replace an index built with a different embedder")
    ret.add_argument("--limit", type=int, default=None, help="run retrieval on only N questions for smoke runs")
    ret.add_argument("--results-dir", type=Path, default=None, help="output directory (default: results/)")
    args = parser.parse_args()
    if args.command == "retrieval":
        print(json.dumps(retrieval(args.fake, args.reindex, args.limit, args.results_dir), indent=2))
    elif args.command == "label":
        label(args.fake, args.reindex, args.limit, args.results_dir)
    elif args.command == "evaluate":
        print(json.dumps(evaluate(args.threshold, args.fake, args.limit, args.results_dir), indent=2))
    elif args.sheet:
        spotcheck_score(args.sheet)
    else:
        spotcheck(args.n, args.seed, args.results_dir)


if __name__ == "__main__":
    main()
