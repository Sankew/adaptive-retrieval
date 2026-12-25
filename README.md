# Adaptive retrieval

[![Checks](https://github.com/Sankew/adaptive-retrieval/actions/workflows/checks.yml/badge.svg?branch=p3-routing)](https://github.com/Sankew/adaptive-retrieval/actions?query=branch%3Ap3-routing)

Some questions can be answered without documents. Others need one passage or evidence from several sources. This project compares three retrieval routes and trains a small classifier to choose the shallowest route judged correct for each question.

The experiment uses documents from a fictional company, Brackwater Robotics. This reduces the chance that company facts already appear in a model's training data, while leaving the model free to answer general-knowledge questions without retrieval.

**Status:** data validation and automated tests pass CI, including database tests with deterministic substitutes. Full retrieval, labelling, training and routing evaluations were run on 2026-12-09 with open models on Google Colab (see [Results](#results)). All judged numbers are **judge unvalidated** until manual review of `results/spotcheck.csv` is completed.

## Retrieval routes

| Route | Context supplied to the generator | Work involved |
|---|---|---|
| `none` | No documents; general knowledge is allowed, with instructions to abstain on company questions | One generation call |
| `light` | Top 3 chunks from exact cosine search in pgvector | Embedding, search and one generation call |
| `deep` | Top 30 chunks, reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2`, with the top 10 retained | Embedding, search, local reranking and one generation call |

Follow-ups are rewritten into standalone questions before routing. That adds a generation call. Retrieval depth changes the context size and local work; it does not guarantee a particular token cost.

```mermaid
flowchart LR
    Q[Question and conversation] --> W[Rewrite follow-ups into standalone questions]
    W --> R[TF-IDF and logistic regression]
    R --> N[No documents]
    R --> L[Top 3 chunks]
    R --> D[Top 30 chunks, reranked to 10]
    N --> G[Generate an answer]
    L --> G
    D --> G
```

## Setup

Use Python 3.12, uv and Docker. Run commands from the repository root.

```bash
uv sync --locked --group models --group dev
docker compose up -d --wait db
docker compose exec db createdb -U postgres adaptive_rag
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/adaptive_rag"
```

Create `adaptive_rag` once. The Compose service binds to local port 5432. If another project already runs pgvector on that port, reuse that server and create this project's separate database there. Indexing rebuilds the project's tables.

Generation and judging support three backends:

- **OpenAI-compatible server (no paid API):** set `OPENAI_BASE_URL` (for example a local vLLM server on a Colab GPU; optionally `JUDGE_OPENAI_BASE_URL` if the judge runs on a separate port). Requests use Python's stdlib `urllib.request`. See [colab/README.md](colab/README.md) for the Colab runner.
- **Gemini API:** model IDs starting with `gemini` use `GEMINI_API_KEY` (effort becomes Gemini's thinking level).
- **Anthropic API:** all other model IDs when `OPENAI_BASE_URL` is unset use `ANTHROPIC_API_KEY`.

Replace the placeholders with actual model IDs that support structured JSON output:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"   # or set ANTHROPIC_API_KEY / GEMINI_API_KEY
export GENERATOR_MODEL="your-generation-model-id"
export JUDGE_MODEL="your-judging-model-id"
```

Local embeddings use `BAAI/bge-small-en-v1.5`; embedding and reranking models are downloaded on first use. On the open-model backend (or whenever price env vars are unset), dollars are omitted and cost is reported as prompt+generated tokens per 1,000 questions and GPU-seconds (generation wall time). To report dollar estimates for a paid API, set both `GENERATOR_INPUT_USD_PER_MILLION` and `GENERATOR_OUTPUT_USD_PER_MILLION`.

## Label, train and evaluate

```bash
uv run --locked --group models python router.py label
uv run --locked python router.py evaluate
uv run --locked python router.py spotcheck
# Review results/spotcheck.csv and fill label_ok with 1 or 0, then:
uv run --locked python router.py spotcheck --sheet results/spotcheck.csv
```

1. **Label:** answer each question on all three routes and judge each answer against its reference. An answer that is exactly the abstention sentence is graded by rule instead of by the judge: right for an unanswerable question, wrong otherwise. The published labels were made before this rule, with the judge grading every answer; the rule gives the same verdict on all 532 exact abstentions in them. The training label is the first correct route in route order (`none < light < deep`). When all routes fail, the label is `deep` and `all_failed` is recorded.
2. **Train:** fit TF-IDF word unigrams and bigrams followed by logistic regression with balanced class weights. Training uses the standalone question. By default, the confidence threshold is chosen by 5-fold `GroupKFold` (grouped by `group`) on `train` only: the lowest-cost threshold whose CV accuracy is within 1 percentage point of always-deep CV accuracy. A top-class probability below the chosen threshold sends the question to `deep`.
3. **Evaluate:** compare the fitted router with fixed routes on the held-out test groups. The threshold curve on test is report-only; the chosen threshold comes from `train` CV (or an explicit `--threshold` override).
4. **Review:** sample up to 40 questions with their history, rewritten query, route answers and verdicts. The completed sheet reports the share of labels confirmed. Sampling refuses to overwrite a sheet with existing review marks. Judged numbers are **judge unvalidated** until hand labels from this review exist.

Labelling makes a generation call for each route and a judging call for each answer the rule above doesn't settle, plus rewrites for follow-ups. It can incur substantial API usage. Complete responses are cached by the full request in `.cache/llm/`; unchanged requests reuse them, while new or failed requests can incur additional charges.

### Effort sweep

`GENERATOR_EFFORT` (answers and rewrites, default `low`) and `JUDGE_EFFORT` (default `high`) set the Anthropic effort level: `low`, `medium`, `high`, `xhigh` or `max`. Both are recorded in `env.json`. Effort is part of the cache key, so each level makes its own calls. Finish the hand review of `results/spotcheck.csv` first: until it's done the judge is unvalidated, and so is any sweep it scores.

```bash
unset OPENAI_BASE_URL   # otherwise the generator goes to the OpenAI-compatible server too
# Keep the judge you hand-checked: same JUDGE_MODEL, served at JUDGE_OPENAI_BASE_URL if it runs on vLLM.
export GENERATOR_MODEL=claude-haiku-5-5 JUDGE_MODEL="your-hand-checked-judge-id"
export GENERATOR_INPUT_USD_PER_MILLION=0.10 GENERATOR_OUTPUT_USD_PER_MILLION=0.50   # Haiku 5.5, prompts up to 100K tokens
for e in low medium high; do
  export GENERATOR_EFFORT=$e   # exported so evaluate records the same level as label
  uv run --locked --group models python router.py label --results-dir results/sweep-generator-$e &&
    uv run --locked python router.py evaluate --results-dir results/sweep-generator-$e
done
unset GENERATOR_EFFORT
```

Compare accuracy and cost per correct answer across the three `routing.json` files, using each run's 95% intervals. Re-running a level reuses its cached answers, so it doesn't measure run-to-run spread.

### Data and splits

The corpus has **47 current documents** in Markdown, HTML and PDF. Some FAQ pages retain outdated statements that conflict with current policy.

`eval/p3.jsonl` contains **428 questions**:

| Type | Count | Purpose |
|---|---|---|
| Single-source | 269 | Find a fact in one document |
| General knowledge | 60 | Test when retrieval is unnecessary |
| Multi-source | 48 | Combine evidence across documents, including two cases designed to exceed the available context |
| Follow-up | 31 | Resolve context across 25 conversations |
| Unanswerable | 20 | Abstain when company information is undocumented |

The training split contains **318 questions in 115 groups**; the test split contains **110 questions in 39 groups**. Paraphrases of a fact stay in one group. Conversations and multi-hop templates are unioned with the single-fact templates they restate or compose, using the declarations in `eval/src/other.py`.

The validator rejects groups, identical question text, identical source/reference-answer combinations, and shared `(source document, number, date or clock-time token)` pairs, small numbers included, across splits under different groups. This catches exact and numeric/date fact overlap; it cannot rule out every semantic paraphrase.

Questions are generated from templates. Edit `eval/src/`, rebuild, then validate:

```bash
uv run --locked python eval/src/build.py
uv run --locked python -m eval.validate
```

### Comparisons and metrics

The report compares **never retrieve**, **always light**, **always deep**, the **router**, and an **oracle**. For each question, the oracle uses route order (`none < light < deep`), matching the question's label: the first correct route in route order, or `deep` when every route fails. Its decisions use verdicts that a deployed router would not have.

The comparison is also reported for company questions alone. Retrieval routes are instructed to use documents only, so general-knowledge questions can otherwise make route selection look better without showing an improvement in retrieval depth.

- **Answer accuracy:** judged correctness, counts and 95% bootstrap intervals obtained by resampling whole groups. Router-versus-baseline differences are paired on the same questions. Judged numbers are **judge unvalidated** until hand labels confirm them.
- **Cost per 1,000 questions:** always reported as prompt + generated tokens per 1,000 questions (`tokens_per_1k`, broken down into `prompt_tokens_per_1k` and `generated_tokens_per_1k`) and GPU-seconds (`gpu_s_per_1k`, generation + applicable rewrite wall time per 1,000 questions), excluding offline judging. Dollars (`usd_per_1k`) are reported only when both `GENERATOR_INPUT_USD_PER_MILLION` and `GENERATOR_OUTPUT_USD_PER_MILLION` are set. The cost definition is written into `results/routing.json`. The router pays for follow-up rewrites even when it selects `none`; fixed routes and the oracle pay for them when retrieving. Cached token counts remain in the estimate, so this is not the bill for an evaluation rerun.
- **Timing:** p50 and p95 for local retrieval (`local_ms`, with the cold-start first question dropped), model latency (`llm_s`), and per-query end-to-end latency (`e2e_s = local_ms / 1000 + rewrite_s + llm_s`). Timings come from the labelling pass; cached model latency reflects the original call. Machine, device and provenance metadata (`meta`) are recorded in `results/env.json`, `results/routing.json`, and `results/retrieval.json`.
- **Route-label accuracy:** overall (with 95% group-bootstrap CI and majority-class baseline), by question type, and for light versus deep (with 95% group-bootstrap CI). Questions where all routes fail are excluded from this metric and counted separately because their `deep` label is arbitrary; `deep_breakdown_train` separates genuine-deep from all-failed counts in train.
- **Misroutes:** questions where the chosen route differs from the training label. A different route can still answer correctly; the CSV includes answer correctness to distinguish those cases.

### Output and failures

Labelling writes `results/labels.jsonl` and `results/env.json`. Evaluation writes `results/routing.json` and `results/misroutes.csv`. Review uses `results/spotcheck.csv`.

Refused, truncated or empty answers count as wrong, with their generation tokens included in cost. Transient API failures and unusable rewrite or judge responses produce error rows, excluded from evaluation and retried on the next labelling run. Invalid credentials or model IDs stop the run. Label files are replaced atomically when a pass finishes; evaluation rejects duplicate IDs and missing question rows.

`label --fake` replaces embeddings and reranking with deterministic substitutes, but **still makes real generation and judging calls**. It writes separate `labels_fake.jsonl` and `env_fake.json` files. Use `evaluate --fake` for those labels. This option is not an API-free smoke test.

### Results

Measured on 2026-12-09 on Google Colab (NVIDIA A100-SXM4-40GB, vLLM 0.35.0 in its own venv, Postgres 16 + pgvector 0.6.0, code at commit `96aef62`) with `BAAI/bge-small-en-v1.5` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, `Qwen/Qwen3-4B-Instruct-2507-FP8` (revision `8591804019c8b22094c3b5b4454e0edc05dffc98`) as generator, and `openai/gpt-oss-20b` (revision `6cee5e81ee83917806bbde320786a8fb61efebee`) as judge. The judge is a larger model from a different family served by vLLM; the code's `effort` setting is not sent to vLLM, so `gpt-oss` ran at its default reasoning level. Reproduce with `colab/run.sh` (see [`colab/README.md`](colab/README.md)). Raw outputs: `results/routing.json`, `results/retrieval.json`, `results/labels.jsonl`, `results/misroutes.csv` and `results/env.json`.

**All judged numbers below are judge unvalidated:** the owner has not yet hand-labelled `results/spotcheck.csv`. Timings and GPU-seconds are wall-clock on that A100 with both vLLM servers sharing the GPU and are not comparable with API latencies.

#### Routing (`results/routing.json`, **judge unvalidated**)

Labelling skipped `error_rows_skipped = 1` (train unanswerable question `p3-414`, invalid JSON from the judge), leaving 317 train questions (222 `light`, 33 `deep`, 62 `none`) and 110 held-out test questions in 39 groups (76 `light`, 14 `deep`, 20 `none`). No route answered correctly on **13 train** and **7 test** questions (`all_routes_failed`; of the 33 train `deep` labels, 20 were genuine `deep` and 13 were `all_failed`). Five-fold `GroupKFold` CV on train selected confidence threshold `0.0` (always-deep CV accuracy 0.814; threshold `0.0` CV accuracy 0.811, within the 0.01 tolerance at lowest cost).

All test questions (`n=110`, 39 groups; **judge unvalidated**):

| System | Judged accuracy (95% CI) | Tokens / 1k | GPU-s / 1k | e2e p50 / p95 (s) | Routes (`none` / `light` / `deep`) |
|---|---:|---:|---:|---:|---:|
| Never retrieve | 20/110, 0.182 (0.105–0.315) | 93,690.9 | 102.09 | 0.079 / 0.232 | 110 / 0 / 0 |
| Always light | 84/110, 0.764 (0.643–0.848) | 413,781.8 | 203.71 | 0.192 / 0.414 | 0 / 110 / 0 |
| Always deep | 91/110, 0.827 (0.712–0.902) | 965,981.8 | 279.95 | 0.268 / 0.658 | 0 / 0 / 110 |
| Router | 86/110, 0.782 (0.714–0.853) | 388,663.6 | 217.95 | 0.192 / 0.526 | 29 / 71 / 10 |
| Oracle | 103/110, 0.936 (0.880–0.986) | 436,945.5 | 254.26 | 0.221 / 0.586 | 20 / 76 / 14 |

Ranges are 95% group-bootstrap intervals. Paired differences (`router_minus_baseline`, `n=110`; **judge unvalidated**):
- `router - never retrieve`: +0.600 (95% CI 0.468 to 0.690)
- `router - always light`: +0.018 (95% CI -0.075 to 0.152)
- `router - always deep`: -0.045 (95% CI -0.137 to 0.085)

The router is **not** significantly better than `always light` or `always deep` (both 95% CIs cross zero), though it uses fewer tokens per 1k than `always deep` (388,663.6 vs 965,981.8). The oracle reaches 103/110 (0.936, 0.880–0.986) at 436,945.5 tokens/1k and 254.26 GPU-s/1k, showing large headroom if routing were more accurate.

Company questions only (`n=96`; **judge unvalidated**):

| System | Judged accuracy (95% CI) | Tokens / 1k | GPU-s / 1k | Routes (`none` / `light` / `deep`) |
|---|---:|---:|---:|---:|
| Never retrieve | 6/96, 0.062 (0.020–0.128) | 91,770.8 | 88.04 | 96 / 0 / 0 |
| Always light | 82/96, 0.854 (0.764–0.923) | 415,989.6 | 216.99 | 0 / 96 / 0 |
| Always deep | 89/96, 0.927 (0.859–0.979) | 971,062.5 | 299.97 | 0 / 0 / 96 |
| Router | 73/96, 0.760 (0.685–0.835) | 421,020.8 | 220.69 | 16 / 71 / 9 |
| Oracle | 89/96, 0.927 (0.859–0.979) | 485,083.3 | 262.41 | 6 / 76 / 14 |

On company questions alone, the router underperforms both retrieval baselines (`router - always light`: -0.094, 95% CI -0.158 to -0.019; `router - always deep`: -0.167, 95% CI -0.226 to -0.100), largely because it sent 16 company questions to `none`.

**Route-label accuracy** (`n=103` test questions, excluding the 7 `all_routes_failed` test questions; **judge unvalidated**): overall 0.757 (95% CI 0.680–0.835), only slightly above the majority-class (`light`) baseline of 0.738 (95% CI 0.592–0.824); `light` vs `deep` 0.747 (95% CI 0.655–0.831). By question type: `general` 0.929, `multi` 0.800, `single` 0.746, `followup` 0.625, `unanswerable` 0.500.

#### Retrieval (`results/retrieval.json`, no LLM judge)

Measured in the same run with `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`n=317` sourced non-followup questions; excludes the 31 follow-ups and 80 questions with no source). The table counts how often a route's chunks include every source document of a question.

| Questions | Light (top 3) | Deep (top 30, reranked to 10) | Top 30 before reranking |
|---|---|---|---|
| Single-source (`n=269`) | 0.967 (0.944–0.988) | 0.985 (0.969–0.997) | 0.996 (0.988–1.000) |
| Multi-source (`n=48`) | **0.479** (0.326–0.630) | **0.833** (0.650–0.959) | 0.917 (0.787–1.000) |

Ranges are 95% intervals from resampling whole question groups.

On multi-source questions light retrieval missed at least one source more than half the time, and deep retrieval recovered 17 of those (`deep_only = 17`, `light_only = 0`). On single-source questions the two are close: deep found 6 sources light missed (`deep_only = 6`), and reranking pushed out 1 that light had (`light_only = 1`).

## Tests without model calls

The test suite uses mocked model clients and deterministic embeddings. Database tests require a dedicated pgvector database and rebuild its tables:

```bash
uv sync --locked --group dev
docker compose exec db createdb -U postgres adaptive_rag_test
TEST_DATABASE_URL="postgresql://postgres:postgres@localhost:5432/adaptive_rag_test" \
  uv run --locked --group dev pytest -q
```

Create the test database once. CI also checks that rebuilding the templates leaves `eval/p3.jsonl` unchanged.

## Limitations

- Synthetic documents, questions and references can share wording and mistakes. Automated verdicts need manual review before supporting performance claims.
- The router learns lexical patterns from one corpus. It does not directly reason about how many documents a question needs.
- Correct abstention can give an unanswerable company question a `none` label. Recognising its wording does not prove the router knows what the corpus covers.
- Conversation history contains reference answers to earlier turns. The experiment does not measure how routing behaves after an earlier answer is wrong.
- The conversation/template overlap map is maintained manually, and exact-match validation cannot detect all related facts.
- Local timing depends on hardware and model device. Cached model timing records earlier network conditions rather than fresh end-to-end request latency.
