# Running on Google Colab (open-model backend)

`colab/run.sh` runs the full `adaptive-retrieval` pipeline on a fresh Colab GPU runtime with PostgreSQL 16 + pgvector and local OpenAI-compatible vLLM servers (no paid API keys required).

## Quick start

1. Mount Google Drive in a Colab cell so `.cache/llm/` and `results/` survive runtime disconnects:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. Check available GPU memory:
   ```bash
   nvidia-smi
   ```
3. Choose open models from Hugging Face based on your VRAM and export them as environment variables (no model IDs are hardcoded in the script):
   - **Use different model families** for the generator and the judge so the judge does not share the generator's biases.
   - **Pick the stronger model as the judge.**
   - **Pin exact Hugging Face revisions** (`GEN_REVISION`, `JUDGE_REVISION`) — passed to `vllm serve --revision` and included in `.cache/llm` keys for reproducibility.
   - **vLLM environment:** `colab/run.sh` installs `VLLM_SPEC` (default `vllm==0.35.0`) into its own Python 3.12 virtualenv at `/content/vllm-venv` (override with `VLLM_VENV`; skipped if that venv already has the pinned version) so it does not conflict with Colab's preinstalled PyTorch.
   - **JSON-schema guided decoding:** the judge requires structured JSON output (`response_format` with `type: "json_schema"`). vLLM supports guided JSON-schema decoding out of the box.
   - **VRAM and context limits:** default split on a 40 GB A100 is `GEN_GPU_UTIL=0.25` and `JUDGE_GPU_UTIL=0.50` (`0.85` when serving one model), leaving room for the embedder and reranker on the same GPU, with `GEN_MAX_MODEL_LEN=16384` and `JUDGE_MAX_MODEL_LEN=32768` (`32768` when serving one model). Override any of these via env vars.

4. Run a smoke test first (`--smoke N` runs `N` questions end to end across retrieval, label, evaluate, and spotcheck, writing to `results/smoke/` so full results are not overwritten):
   ```bash
   export GEN_MODEL="<org/generator-model>"
   export JUDGE_MODEL="<org/judge-model>"
   export GEN_REVISION="<hf-commit-sha>"
   export JUDGE_REVISION="<hf-commit-sha>"
   bash colab/run.sh --smoke 10
   ```
5. Run the full evaluation:
   ```bash
   bash colab/run.sh
   ```

## Persistence and resumption

When `/content/drive/MyDrive` is mounted, `colab/run.sh` symlinks `.cache/llm/` and `results/` to `/content/drive/MyDrive/rag-projects/adaptive-retrieval/` (override with `DRIVE_DIR`). If the Colab session disconnects, rerunning `colab/run.sh` reuses cached model responses for free.

## Validation note

All automated judge scores are **judge unvalidated** until you manually review `results/spotcheck.csv` (set `label_ok` to `1` or `0`) and score it with:

```bash
uv run --locked python router.py spotcheck --sheet results/spotcheck.csv
```
