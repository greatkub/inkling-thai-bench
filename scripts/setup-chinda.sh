#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
chinda_revision=30aa8968a7f707889580d91ea38c0d99cc3f0350
if [[ ! -d .chinda-eval/.git ]]; then
    git init -q .chinda-eval
    git -C .chinda-eval fetch --depth=1 https://github.com/iapp-technology/chinda-eval.git "$chinda_revision"
    git -C .chinda-eval checkout --detach FETCH_HEAD
fi
if [[ $(git -C .chinda-eval rev-parse HEAD) != "$chinda_revision" ]]; then
    echo "Expected Chinda-Eval revision $chinda_revision in .chinda-eval." >&2
    exit 1
fi
if ! git -C .chinda-eval apply --reverse --check ../scripts/chinda-smoke.patch 2>/dev/null; then
    git -C .chinda-eval apply ../scripts/chinda-smoke.patch
fi

export UV_CACHE_DIR="$PWD/.local/uv/cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.local/uv/python"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.11 .venv
fi
uv pip install --python .venv/bin/python -e .chinda-eval 'httpx==0.28.1' 'immutabledict==4.2.2' 'pythainlp==5.4.0' 'python-crfsuite==0.9.11'

export HF_HOME="$PWD/.local/huggingface" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
mkdir -p .local/nltk_data
.venv/bin/python - <<'PY'
import nltk
from huggingface_hub import hf_hub_download

hf_hub_download(
    'typhoon-ai/ifeval-th', 'ifeval_th.jsonl', repo_type='dataset',
    revision='59b075b8bbfe2943a934b9914a8d26e9b16b4168', local_dir='.local/datasets/ifeval-th',
)
hf_hub_download(
    'iapp/openthaieval', 'data/test.parquet', repo_type='dataset',
    revision='5041d2c382ccf5efa4dd0594842af04709552949', local_dir='.local/datasets/openthaieval',
)
nltk.download('punkt_tab', download_dir='.local/nltk_data', quiet=True, raise_on_error=True)
PY
