#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo=.local/ThaiOCRBench
revision=f10059350d76170a363566b25160b2464b256333
mkdir -p .local
if [[ ! -d "$repo" ]]; then
    git clone https://github.com/scbdatax/ThaiOCRBench.git "$repo"
fi
git -C "$repo" checkout --detach "$revision"
uv pip install --python .venv/bin/python \
    distance==0.1.3 apted==1.0.3 lxml==6.2.0 zss==1.2.0 Levenshtein==0.27.6 \
    editdistance==0.8.1 nltk==3.10.4 jieba==0.42.1 ipdb==0.13.13 \
    pythainlp==5.4.0 pyarrow==26.0.1 huggingface-hub==2.5.0 numpy==2.4.6 tqdm==4.70.1 Pillow==13.0.0
.venv/bin/python -m nltk.downloader -d .local/nltk_data wordnet
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("typhoon-ai/ThaiOCRBench", repo_type="dataset",
                  revision="ca610d1ab33059e721251137ab1f19f936b87648",
                  allow_patterns=["data/*.parquet", "README.md"],
                  local_dir=".local/datasets/thaiocrbench")
PY
