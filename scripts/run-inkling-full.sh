#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
inkling_snapshot="$HOME/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1"
inkling_weights="${INKLING_WEIGHTS:-$inkling_snapshot/Inkling-2-Mini-UD-Q4_K_M.gguf}"
inkling_projector="${INKLING_PROJECTOR:-$inkling_snapshot/mmproj-BF16.gguf}"
inkling_server="${INKLING_LLAMA_SERVER:-.local/ollama/llama-server}"
inkling_port=11437
inkling_slots=3
served_model=inkling-2-mini-ud-q4-k-m
slot_context=8192
reasoning_options=(--reasoning-effort low --reasoning-budget 512)
case "${1:-full}" in
    full) inkling_run=outputs/inkling-full ;;
    mtbench|recall) inkling_run=outputs/thai-detail/inkling-2-mini-ud-q4-k-m/$1 ;;
    ifeval-th-native) inkling_run=outputs/inkling-full/ifeval-th-native ;;
    thaiocr-smoke|thaiocr-full)
        inkling_run=outputs/thaiocrbench/official-low
        slot_context=24576
        ;;
    judge)
        judge_snapshot="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
        inkling_weights="${JUDGE_WEIGHTS:-$judge_snapshot/Qwen3.8-27B-UD-Q4_K_M.gguf}"
        inkling_projector="${JUDGE_PROJECTOR:-$judge_snapshot/mmproj-BF16.gguf}"
        served_model=qwen3.8-27b-ud-q4-k-m
        inkling_port=11438
        slot_context=12288
        reasoning_options=(--reasoning off --reasoning-budget 0)
        inkling_run=outputs/thai-detail/inkling-2-mini-ud-q4-k-m/mtbench-judge
        ;;
    *) echo "Usage: bash scripts/run-inkling-full.sh [full|mtbench|recall|judge|ifeval-th-native|thaiocr-smoke|thaiocr-full]" >&2; exit 2 ;;
esac
mkdir -p "$inkling_run"

if [[ ! -x "$inkling_server" || ! -f "$inkling_weights" || ! -f "$inkling_projector" ]]; then
    echo "Missing llama-server, model weights or multimodal projector for this run." >&2
    exit 1
fi

"$inkling_server" --model "$inkling_weights" --mmproj "$inkling_projector" \
    --alias "$served_model" --host 127.0.0.1 --port "$inkling_port" \
    --ctx-size "$((slot_context * inkling_slots))" --parallel "$inkling_slots" --n-gpu-layers all \
    --jinja --reasoning-format deepseek "${reasoning_options[@]}" \
    --no-webui >> "$inkling_run/llama-server.log" 2>&1 &
inkling_server_pid=$!
trap 'kill "$inkling_server_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -i -w "$$" &
fi

for ((attempt = 0; attempt < 90; attempt++)); do
    if ! kill -0 "$inkling_server_pid" 2>/dev/null; then
        echo "llama-server exited before becoming ready. See $inkling_run/llama-server.log." >&2
        exit 1
    fi
    if curl --fail --silent --max-time 2 "http://127.0.0.1:$inkling_port/health" >/dev/null; then
        inkling_ready=1
        break
    fi
    sleep 1
done
if [[ ${inkling_ready:-0} != 1 ]]; then
    echo "llama-server did not become ready. See $inkling_run/llama-server.log." >&2
    exit 1
fi

export INKLING_API_URL="http://127.0.0.1:$inkling_port/v1/chat/completions"
export INKLING_MODEL=inkling-2-mini-ud-q4-k-m INKLING_BATCH_SIZE="$inkling_slots"
if [[ ${1:-full} == thaiocr-* ]]; then
    .venv/bin/python scripts/thaiocr.py "${1#thaiocr-}"
    exit
fi
if [[ ${1:-full} == ifeval-th-native ]]; then
    bash scripts/run-inkling.sh ifeval-th-native
    exit
fi
if [[ ${1:-full} == judge ]]; then
    .venv/bin/python scripts/judge_thai_mt.py --target "$INKLING_MODEL" --judge "$served_model" --url "$INKLING_API_URL"
    exit
fi
if [[ ${1:-full} != full ]]; then
    .venv/bin/python scripts/thai_detail.py "$1" --model "$INKLING_MODEL" --url "$INKLING_API_URL" --workers "$inkling_slots"
    exit
fi
bash scripts/run-inkling.sh ifeval-th
.venv/bin/python scripts/rescore-ifeval-th.py
bash scripts/run-inkling.sh openthaieval
