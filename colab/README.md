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
   - **Pin exact Hugging Face revisions** (`GEN_REVISION`, `JUDGE_REVISION`) for reproducibility.
   - **JSON-schema guided decoding:** the judge requires structured JSON output (`response_format` with `type: "json_schema"`). vLLM supports guided JSON-schema decoding out of the box.
   - Adjust `--gpu-memory-utilization` via `GEN_GPU_UTIL` and `JUDGE_GPU_UTIL` (default `0.45` each when serving two models on one GPU, or `0.85` when serving one model).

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
