#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv/bin/evalscope || ! -f .local/datasets/ifeval-th/ifeval_th.jsonl || ! -f .local/datasets/openthaieval/data/test.parquet ]]; then
    echo "Run bash scripts/setup-chinda.sh before starting the benchmark." >&2
    exit 1
fi

served_model="${INKLING_MODEL:-inkling-2-mini-ud-q4-k-m}"
if [[ $served_model == inkling-2-mini-ud-q4-k-m ]]; then
    model_id=inkling-2-mini
    full_root=outputs/inkling-full
    smoke_root=outputs/inkling-smoke
else
    model_id="${CHINDA_MODEL_ID:-${served_model//\//--}}"
    if [[ ! $model_id =~ ^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$ || $model_id == inkling-2-mini-ud-q4-k-m ]]; then
        echo "Set CHINDA_MODEL_ID to a distinct filename-safe candidate ID." >&2
        exit 2
    fi
    full_root="outputs/thai-detail/$model_id/chinda"
    smoke_root="outputs/thai-detail/$model_id/smoke"
fi

case "${1:-}" in
    smoke)
        run_options=(--datasets ifeval-th openthaieval --limit 10 --work-dir "$smoke_root")
        ;;
    ifeval-th|openthaieval|openthaieval-text|ifeval-th-native)
        run_dir="$full_root/$1"
        if [[ $1 == ifeval-th && $served_model == inkling-2-mini-ud-q4-k-m ]]; then
            previous_dir="$run_dir"
            run_dir="outputs/inkling-full/ifeval-th-crf"
            pred_file="predictions/inkling-2-mini/ifeval-th_default.jsonl"
            if [[ -f "$previous_dir/$pred_file" && ! -e "$run_dir/$pred_file" ]]; then
                mkdir -p "$run_dir/predictions/inkling-2-mini"
                cp "$previous_dir/$pred_file" "$run_dir/$pred_file.tmp"
                mv "$run_dir/$pred_file.tmp" "$run_dir/$pred_file"
            fi
        fi
        mkdir -p "$run_dir"
        if [[ $served_model != inkling-2-mini-ud-q4-k-m ]]; then
            marker="$run_dir/served-model.txt"
            if [[ -e $marker && $(cat "$marker") != "$served_model" ]]; then
                echo "Candidate ID already belongs to a different served model." >&2
                exit 2
            fi
            printf '%s\n' "$served_model" > "$marker"
        fi
        dataset="$1"
        if [[ $dataset == ifeval-th-native ]]; then
            dataset=ifeval-th
        elif [[ $dataset == openthaieval-text ]]; then
            dataset=openthaieval
        fi
        run_options=(--datasets "$dataset" --use-cache "$run_dir")
        ;;
    *)
        echo "Usage: bash scripts/run-inkling.sh {smoke|ifeval-th|ifeval-th-native|openthaieval|openthaieval-text}" >&2
        exit 2
        ;;
esac

dataset_options='{"ifeval-th":{"local_path":".local/datasets/ifeval-th"},"openthaieval":{"local_path":".local/datasets/openthaieval/data/test.parquet"}}'
if [[ $1 == ifeval-th-native ]]; then
    dataset_options='{"ifeval-th":{"local_path":".local/datasets/ifeval-th","prompt_template":"{question}"}}'
fi
if [[ $1 == openthaieval ]]; then
    if [[ ! -d .local/datasets/openthaieval/images ]]; then
        echo "Run .venv/bin/python scripts/fetch-openthaieval-images.py before the full OpenThaiEval run." >&2
        exit 1
    fi
    dataset_options='{"openthaieval":{"local_path":".local/datasets/openthaieval/data/test.parquet","extra_params":{"image_dir":".local/datasets/openthaieval/images"}}}'
fi

export HF_HOME="$PWD/.local/huggingface" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export EVALSCOPE_CACHE="$PWD/.local/evalscope" MODELSCOPE_CACHE="$PWD/.local/modelscope"
export MPLCONFIGDIR="$PWD/.local/matplotlib" NLTK_DATA="$PWD/.local/nltk_data"
export PYTHAINLP_DATA="$PWD/.local/pythainlp" CHINDA_FAIL_ON_API_ERROR=1
if [[ $1 != openthaieval* ]]; then
    .venv/bin/python scripts/rescore-ifeval-th.py --preflight
fi

exec .venv/bin/evalscope eval \
    --model "$served_model" \
    --model-id "$model_id" \
    --api-url "${INKLING_API_URL:-http://127.0.0.1:11437/v1/chat/completions}" \
    --api-key EMPTY \
    --eval-type openai_api \
    --dataset-hub huggingface \
    --dataset-args "$dataset_options" \
    --eval-batch-size "${INKLING_BATCH_SIZE:-1}" \
    --generation-config '{"temperature":0.0,"max_tokens":4096,"reasoning_effort":"low","timeout":240}' \
    "${run_options[@]}"
