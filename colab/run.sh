#!/usr/bin/env bash
set -euo pipefail

# Run the adaptive-retrieval evaluation on a fresh Colab GPU runtime using local vLLM servers.
# Usage:
#   GEN_MODEL=<org/gen-model> JUDGE_MODEL=<org/judge-model> bash colab/run.sh [--smoke N]

SMOKE_N=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE_N="${2:?--smoke requires a positive integer N}"
      if [[ ! "$SMOKE_N" =~ ^[1-9][0-9]*$ ]]; then
        echo "--smoke requires a positive integer N, got: $SMOKE_N" >&2
        exit 2
      fi
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Usage: GEN_MODEL=... JUDGE_MODEL=... bash colab/run.sh [--smoke N]" >&2
      exit 2
      ;;
  esac
done

GEN_MODEL="${GEN_MODEL:-${GENERATOR_MODEL:-}}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
if [[ -z "$GEN_MODEL" || -z "$JUDGE_MODEL" ]]; then
  echo "Set GEN_MODEL (or GENERATOR_MODEL) and JUDGE_MODEL in the environment." >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 1. Persist .cache/llm and results/ on Google Drive when mounted so disconnects resume for free.
link_drive_dir() {
  local local_dir="$1" drive_dir="$2"
  mkdir -p "$drive_dir"
  if [[ -L "$local_dir" ]]; then
    return 0
  fi
  if [[ -e "$local_dir" ]]; then
    if [[ ! -d "$local_dir" ]]; then
      echo "Cannot link $local_dir: exists and is not a directory" >&2
      return 1
    fi
    local rel src dst kept_drive=0
    while IFS= read -r -d '' src; do
      rel="${src#"$local_dir"/}"
      dst="$drive_dir/$rel"
      if [[ -e "$dst" || -L "$dst" ]]; then
        if [[ -f "$src" && -f "$dst" ]] && cmp -s "$src" "$dst"; then
          continue
        fi
        kept_drive=1  # Drive's copy is from an earlier run: keep it; the clone's copy is set aside below
        continue
      fi
      mkdir -p "$(dirname "$dst")"
      cp -Pp "$src" "$dst"
    done < <(find "$local_dir" -mindepth 1 \( -type f -o -type l \) -print0)
    local backup="${local_dir}.bak.$$"
    mv "$local_dir" "$backup"
    if ! ln -s "$drive_dir" "$local_dir"; then
      mv "$backup" "$local_dir"
      return 1
    fi
    if (( kept_drive )); then
      echo "Kept Drive copies where they differed from this clone; the clone's versions are in $backup" >&2
    else
      rm -rf "$backup"
    fi
  else
    ln -s "$drive_dir" "$local_dir"
  fi
}

DRIVE_BASE="${DRIVE_DIR:-/content/drive/MyDrive/rag-projects/adaptive-retrieval}"
if [[ -d "/content/drive/MyDrive" ]]; then
  mkdir -p "$REPO_ROOT/.cache"
  link_drive_dir "$REPO_ROOT/.cache/llm" "$DRIVE_BASE/.cache/llm"
  link_drive_dir "$REPO_ROOT/results" "$DRIVE_BASE/results"
  echo "Persisting .cache/llm and results/ to $DRIVE_BASE"
fi

# 2. Install PostgreSQL 16 + pgvector (fall back to building pgvector from source if apt package is missing).
if ! command -v psql >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq postgresql-16 postgresql-16-pgvector || {
    apt-get install -y -qq postgresql-16 postgresql-server-dev-16 build-essential git
    tmp_pgv="$(mktemp -d)"
    git clone --depth 1 https://github.com/pgvector/pgvector.git "$tmp_pgv"
    make -C "$tmp_pgv"
    make -C "$tmp_pgv" install
    rm -rf "$tmp_pgv"
  }
fi

pg_ctlcluster 16 main status >/dev/null 2>&1 || pg_ctlcluster 16 main start
su - postgres -c "psql -c \"ALTER USER postgres WITH PASSWORD 'postgres';\"" >/dev/null
su - postgres -c "psql -tc \"SELECT 1 FROM pg_database WHERE datname = 'adaptive_rag'\" | grep -q 1 || createdb adaptive_rag"
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/adaptive_rag"

# 3. Install uv (if needed) and sync locked project dependencies.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --locked --group models --group dev

# 4. Install vLLM into its own Python 3.12 venv (avoid fighting Colab's preinstalled torch).
VLLM_VENV="${VLLM_VENV:-/content/vllm-venv}"
VLLM_BIN="${VLLM_VENV}/bin/vllm"
VLLM_SPEC="${VLLM_SPEC:-vllm==0.35.0}"
VLLM_WANT="${VLLM_SPEC#vllm==}"  # equals VLLM_SPEC when the spec isn't an exact pin
VLLM_HAVE="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
if [[ ! -x "$VLLM_BIN" || ( "$VLLM_WANT" != "$VLLM_SPEC" && "$VLLM_HAVE" != "$VLLM_WANT" ) ]]; then
  uv venv "$VLLM_VENV" --python 3.12 --allow-existing
  VIRTUAL_ENV="$VLLM_VENV" uv pip install "$VLLM_SPEC"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  export GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
  echo "Detected GPU: $GPU_NAME"
fi

VLLM_DTYPE="${VLLM_DTYPE:-}"
if [[ -z "$VLLM_DTYPE" && "${GPU_NAME:-}" =~ (T4|V100) ]]; then
  VLLM_DTYPE="half"
  echo "Using --dtype half for ${GPU_NAME} (no native BF16)"
fi

# 5. Start vLLM server(s) and wait for /v1/models.
PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

wait_for_vllm() {
  local port="$1" pid="$2" expected_model="$3" log_file="$4"
  local url="http://127.0.0.1:${port}/v1/models"
  local body=""
  echo "Waiting for vLLM (${expected_model}) on port ${port} (pid ${pid})..."
  for _ in $(seq 1 180); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "vLLM process ${pid} exited before becoming ready on port ${port}. Log (${log_file}):" >&2
      tail -n 80 "$log_file" >&2 || true
      return 1
    fi
    if body="$(curl -fsS --connect-timeout 2 --max-time 5 "$url" 2>/dev/null)"; then
      if python3 -c 'import json, sys; data = json.loads(sys.argv[1]); sys.exit(0 if any(isinstance(m, dict) and m.get("id") == sys.argv[2] for m in data.get("data", [])) else 1)' "$body" "$expected_model" 2>/dev/null; then
        echo "vLLM ready on port ${port} serving ${expected_model}"
        return 0
      fi
    fi
    sleep 2
  done
  echo "Timed out waiting for vLLM (${expected_model}) on port ${port}. Log (${log_file}):" >&2
  tail -n 80 "$log_file" >&2 || true
  return 1
}

GEN_PORT="${GEN_PORT:-8000}"
JUDGE_PORT="${JUDGE_PORT:-8001}"

unset JUDGE_OPENAI_BASE_URL  # set below only when a separate judge server starts; never inherit an old one
if [[ "$GEN_MODEL" == "$JUDGE_MODEL" && "${GEN_REVISION:-}" != "${JUDGE_REVISION:-}" ]]; then
  echo "error: generator and judge are the same model but GEN_REVISION and JUDGE_REVISION differ; one server can't serve two revisions" >&2
  exit 1
fi
if [[ "$JUDGE_MODEL" == "$GEN_MODEL" ]]; then
  GEN_UTIL="${GEN_GPU_UTIL:-0.85}"
  GEN_MAX_MODEL_LEN="${GEN_MAX_MODEL_LEN:-32768}"
else
  GEN_UTIL="${GEN_GPU_UTIL:-0.25}"
  JUDGE_UTIL="${JUDGE_GPU_UTIL:-0.50}"
  GEN_MAX_MODEL_LEN="${GEN_MAX_MODEL_LEN:-16384}"
  JUDGE_MAX_MODEL_LEN="${JUDGE_MAX_MODEL_LEN:-32768}"
fi

GEN_ARGS=(serve "$GEN_MODEL" --host 127.0.0.1 --port "$GEN_PORT" --gpu-memory-utilization "$GEN_UTIL" --max-model-len "$GEN_MAX_MODEL_LEN")
[[ -n "$VLLM_DTYPE" ]] && GEN_ARGS+=(--dtype "$VLLM_DTYPE")
if [[ -n "${GEN_REVISION:-}" ]]; then
  export GEN_REVISION
  GEN_ARGS+=(--revision "$GEN_REVISION")
fi
"$VLLM_BIN" "${GEN_ARGS[@]}" > /tmp/vllm_gen.log 2>&1 &
GEN_PID=$!
PIDS+=("$GEN_PID")
# Start the judge only after the generator is up: vLLM sizes its KV cache from free memory at startup,
# so two servers profiling at once starve each other.
wait_for_vllm "$GEN_PORT" "$GEN_PID" "$GEN_MODEL" /tmp/vllm_gen.log

if [[ "$JUDGE_MODEL" != "$GEN_MODEL" ]]; then
  JUDGE_ARGS=(serve "$JUDGE_MODEL" --host 127.0.0.1 --port "$JUDGE_PORT" --gpu-memory-utilization "$JUDGE_UTIL" --max-model-len "$JUDGE_MAX_MODEL_LEN")
  [[ -n "$VLLM_DTYPE" ]] && JUDGE_ARGS+=(--dtype "$VLLM_DTYPE")
  if [[ -n "${JUDGE_REVISION:-}" ]]; then
    export JUDGE_REVISION
    JUDGE_ARGS+=(--revision "$JUDGE_REVISION")
  fi
  "$VLLM_BIN" "${JUDGE_ARGS[@]}" > /tmp/vllm_judge.log 2>&1 &
  JUDGE_PID=$!
  PIDS+=("$JUDGE_PID")
fi

if [[ "$JUDGE_MODEL" != "$GEN_MODEL" ]]; then
  wait_for_vllm "$JUDGE_PORT" "$JUDGE_PID" "$JUDGE_MODEL" /tmp/vllm_judge.log
  export JUDGE_OPENAI_BASE_URL="http://127.0.0.1:${JUDGE_PORT}/v1"
fi

export GENERATOR_MODEL="$GEN_MODEL"
export JUDGE_MODEL="$JUDGE_MODEL"
export OPENAI_BASE_URL="http://127.0.0.1:${GEN_PORT}/v1"

# 6. Run evaluation commands.
LIMIT_ARGS=()
SPOT_ARGS=()
RESULTS_ARGS=()
OUT_DIR="$REPO_ROOT/results"
if [[ -n "$SMOKE_N" ]]; then
  echo "Running smoke test with N=${SMOKE_N} questions..."
  OUT_DIR="$REPO_ROOT/results/smoke"
  LIMIT_ARGS=(--limit "$SMOKE_N")
  SPOT_ARGS=(--n "$SMOKE_N")
  RESULTS_ARGS=(--results-dir "$OUT_DIR")
fi

uv run --locked --group models python router.py retrieval "${LIMIT_ARGS[@]}" "${RESULTS_ARGS[@]}"
uv run --locked --group models python router.py label "${LIMIT_ARGS[@]}" "${RESULTS_ARGS[@]}"
uv run --locked python router.py evaluate "${LIMIT_ARGS[@]}" "${RESULTS_ARGS[@]}"
uv run --locked python router.py spotcheck "${SPOT_ARGS[@]}" "${RESULTS_ARGS[@]}"

echo "Done. Results written to $OUT_DIR/"
echo "Reminder: judged metrics are 'judge unvalidated' until $OUT_DIR/spotcheck.csv is reviewed by hand."
