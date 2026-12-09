# Adaptive retrieval

[![Checks](https://github.com/Sankew/adaptive-retrieval/actions/workflows/checks.yml/badge.svg?branch=p3-routing)](https://github.com/Sankew/adaptive-retrieval/actions?query=branch%3Ap3-routing)

Some questions can be answered without documents. Others need one passage or evidence from several sources. This project compares three retrieval routes and trains a small classifier to choose the shallowest route judged correct for each question.

The experiment uses documents from a fictional company, Brackwater Robotics. This reduces the chance that company facts already appear in a model's training data, while leaving the model free to answer general-knowledge questions without retrieval.

**Status:** data validation and automated tests pass CI, including database tests with deterministic substitutes. Retrieval has been measured with the real embedding and reranking models (see [Retrieval results](#retrieval-results)). Labelling, training and the route comparison need a generation model and have not been run, so there are no accuracy or cost results yet.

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

1. **Label:** answer each question on all three routes and judge each answer against its reference. The training label is the first correct route in route order (`none < light < deep`). When all routes fail, the label is `deep` and `all_failed` is recorded.
2. **Train:** fit TF-IDF word unigrams and bigrams followed by logistic regression with balanced class weights. Training uses the standalone question. By default, the confidence threshold is chosen by 5-fold `GroupKFold` (grouped by `group`) on `train` only: the lowest-cost threshold whose CV accuracy is within 1 percentage point of always-deep CV accuracy. A top-class probability below the chosen threshold sends the question to `deep`.
3. **Evaluate:** compare the fitted router with fixed routes on the held-out test groups. The threshold curve on test is report-only; the chosen threshold comes from `train` CV (or an explicit `--threshold` override).
4. **Review:** sample up to 40 questions with their history, rewritten query, route answers and verdicts. The completed sheet reports the share of labels confirmed. Sampling refuses to overwrite a sheet with existing review marks. Judged numbers are **judge unvalidated** until hand labels from this review exist.

Labelling makes generation and judging calls for each route, plus rewrites for follow-ups. It can incur substantial API usage. Complete responses are cached by the full request in `.cache/llm/`; unchanged requests reuse them, while new or failed requests can incur additional charges.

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

The validator rejects groups, identical question text, identical source/reference-answer combinations, and shared `(source document, number-or-date token)` pairs (outside a small whitelist of generic small integers) across splits under different groups. This catches exact and numeric/date fact overlap; it cannot rule out every semantic paraphrase.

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

Refused or truncated answers count as wrong, with their generation tokens included in cost. Transient API failures and unusable rewrite or judge responses produce error rows, excluded from evaluation and retried on the next labelling run. Invalid credentials or model IDs stop the run. Label files are replaced atomically when a pass finishes; evaluation rejects duplicate IDs and missing question rows.

`label --fake` replaces embeddings and reranking with deterministic substitutes, but **still makes real generation and judging calls**. It writes separate `labels_fake.jsonl` and `env_fake.json` files. Use `evaluate --fake` for those labels. This option is not an API-free smoke test.

### Retrieval results

Measured on 2026-10-13 with `BAAI/bge-small-en-v1.5` and the `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker; no generation model was called (`uv run --locked --group models python router.py retrieval`, output in `results/retrieval.json`). The table counts how often a route's chunks include every source document of a question. It says nothing about whether the answer would be right, and it leaves out the 31 follow-ups, which need the model's rewrite, and the 80 questions with no source.

| Questions | Light (top 3) | Deep (top 30, reranked to 10) | Top 30 before reranking |
|---|---|---|---|
| Single-source (269) | 96.7% (94.2–98.8) | 98.5% (96.9–99.6) | 99.6% |
| Multi-source (48) | **47.9%** (31.8–63.6) | **83.3%** (65.9–95.9) | 91.7% |

Ranges are 95% intervals from resampling whole question groups.

On multi-source questions light retrieval missed at least one source more than half the time, and deep retrieval recovered 17 of those. On single-source questions the two are close: deep found 6 sources light missed, and reranking pushed out 1 that light had.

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
