# Inkling 2 Mini Thai evaluation

See the [Thai comparison report](reports/inkling-thai/README.md), [per-task breakdown](reports/inkling-thai/breakdown.md) and [machine-readable scores](reports/inkling-thai/scores.json). IFEval-TH strict is **178/215 (82.79%) with verbatim dataset prompts** and **179/215 (83.26%) with the original Chinda prompts**. The initial evaluation silently counted Thai sentences as zero when the CRF tokenizer dependency was missing. Setup now pins the dependency and the runner checks a known Thai sentence split.

The first run scores ten IFEval-TH prompts and ten OpenThaiEval questions with Chinda-Eval. The setup pins the Chinda-Eval checkout and both Hugging Face dataset revisions. It applies a local patch that connects IFEval-TH to Chinda-Eval’s Thai scorer and lets OpenThaiEval read the pinned Parquet file. OpenThaiEval takes the first ten answerable, single-answer multiple-choice questions that can be evaluated without images.

## Setup and run

Run from the repo root with `git` and `uv` available.

```bash
bash scripts/setup-chinda.sh
```

This run uses the Apple Silicon `llama-server` shipped with Ollama 0.40.19 (commit `52f6e0247`) and [Unsloth’s Inkling 2 Mini UD-Q4_K_M checkpoint](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1). Start the server in a separate terminal from the repo root. The path below points to the checkpoint already cached on this Mac.

```bash
inkling_weights="$HOME/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_M.gguf"
.local/ollama/llama-server --model "$inkling_weights" \
  --alias inkling-2-mini-ud-q4-k-m --host 127.0.0.1 --port 11437 \
  --ctx-size 8192 --parallel 1 --n-gpu-layers all --jinja \
  --reasoning-format deepseek --reasoning-effort low --reasoning-budget 512
```

Run the benchmark in another terminal. Set `INKLING_MODEL` and `INKLING_API_URL` if your server uses a different alias or endpoint.

```bash
bash scripts/smoke-inkling.sh
```

Each run writes timestamped predictions, reviews, configuration, logs, and JSON reports under `outputs/inkling-smoke/`. The smoke configuration uses temperature 0, low reasoning effort, and a 4,096-token completion cap. The ten-item scores are for checking the pipeline and inspecting failures.

## Full benchmarks

With the smoke server stopped, run from the same repo root.

```bash
.venv/bin/python scripts/fetch-openthaieval-images.py
bash scripts/run-inkling-full.sh
```

The runner starts and stops its own local llama.cpp server, loads the cached multimodal projector, and uses three concurrent slots with 8,192 tokens of context each. It keeps the smoke test’s decoding settings and 512-token reasoning budget. Set `INKLING_WEIGHTS`, `INKLING_PROJECTOR`, or `INKLING_LLAMA_SERVER` to use different local paths.

IFEval-TH runs all 215 prompts. OpenThaiEval includes 1,169 answerable single-choice questions from the pinned 1,232-row dataset. This includes 19 questions with their linked figures. The answer key scorer excludes 48 rows marked unanswerable, six answerable free-response rows, and nine answerable multiple-answer rows.

Current Chinda reports live under `outputs/inkling-full/ifeval-th-crf/` and `outputs/inkling-full/openthaieval/`. The first IFEval-TH checkpoint at `outputs/inkling-full/ifeval-th/` is the historical run. The corrected directory reuses its predictions and regenerates reviews. Rerun the full command to resume with the same model, datasets and settings.

## Thai dialogue and recall

Download the pinned MT-Bench Thai questions. The runner verifies the SHA-256 before generation. The recall dataset is included in [benchmarks/thai-recall-v1.json](benchmarks/thai-recall-v1.json).

```bash
mkdir -p .local/datasets
curl -fL https://huggingface.co/datasets/ThaiLLM-Leaderboard/mt-bench-thai/resolve/d6d56093cfb358b4faaed34a466ec2b19715aea0/mt_bench_thai_full.json -o .local/datasets/mt_bench_thai_full.json
bash scripts/run-inkling-full.sh mtbench
bash scripts/run-inkling-full.sh recall
bash scripts/run-inkling-full.sh judge
bash scripts/run-inkling-full.sh ifeval-th-native
.venv/bin/python scripts/rescore-ifeval-th.py
.venv/bin/python scripts/summarize_thai.py
```

Each generation step starts and stops its own local server and checkpoints one answer per file. Use the commands sequentially on a 36 GB Mac. The judge step uses [Qwen3.8-27B UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9), a different checkpoint from Inkling, with the exact rubric saved in `outputs/thai-detail/inkling-2-mini-ud-q4-k-m/mtbench-judge/run.json`. Set `JUDGE_WEIGHTS` and `JUDGE_PROJECTOR` to relocate that checkpoint.

The pinned Chinda adapter formats its default IFEval introduction twice. The `ifeval-th-native` sensitivity run generates fresh predictions using the dataset's raw user prompts and the same decoding settings. It uses a separate cache. To build the four primary suites without that extra run, pass `--skip-native` to the summary command.

For a new local candidate, serve it with a distinct model alias and record its weights, quantization, backend, chat template, context and reasoning budget. Point the generation scripts at its OpenAI-compatible endpoint. The commands below use example ports and model aliases. Preserve the seed, temperatures, limits and judge when comparing.

```bash
INKLING_MODEL=candidate-b INKLING_API_URL=http://127.0.0.1:8000/v1/chat/completions bash scripts/run-inkling.sh ifeval-th-native
INKLING_MODEL=candidate-b INKLING_API_URL=http://127.0.0.1:8000/v1/chat/completions bash scripts/run-inkling.sh openthaieval
.venv/bin/python scripts/thai_detail.py mtbench --model candidate-b --url http://127.0.0.1:8000/v1/chat/completions
.venv/bin/python scripts/thai_detail.py recall --model candidate-b --url http://127.0.0.1:8000/v1/chat/completions
.venv/bin/python scripts/judge_thai_mt.py --target candidate-b --judge qwen3.8-27b-ud-q4-k-m --url http://127.0.0.1:11438/v1/chat/completions
.venv/bin/python scripts/summarize_thai.py --compare-model candidate-b
```

For a text-only candidate, use `openthaieval-text` in the Chinda command. This selects the 1,150 items without figures. The comparison command checks their IDs and rendered prompts against the corresponding Inkling outputs. The full 1,169-item command requires image input.

The judge command for other candidates expects its own judge server already running. For a human review, export a randomized form with the command below. Supply a second completed MT-Bench directory before `--out` for pairwise A/B presentation. Give raters `form.jsonl` and keep `organizer-key.json` with the organizer. Rate content, instruction following and Thai register separately on the rubric's 1–5 scale, and continuity on turn two. Use a new output directory for each round.

```bash
.venv/bin/python scripts/prepare_thai_review.py outputs/thai-detail/inkling-2-mini-ud-q4-k-m/mtbench --out outputs/thai-detail/native-review
```

## ThaiOCRBench image understanding

The [ThaiOCRBench report](reports/thaiocrbench/README.md) tracks the 26-image smoke test and the full 2,808-item evaluation across 13 tasks. The smoke test selects two items from each of the 13 tasks. It also checks image delivery with two synthetic images and replays 26 reference predictions through the evaluator.

After the environment setup above, run these commands from the repo root with the local model weights, BF16 projector and llama-server available.

```bash
bash scripts/setup-thaiocr.sh
bash scripts/run-inkling-full.sh thaiocr-smoke
bash scripts/run-inkling-full.sh thaiocr-full
.venv/bin/python scripts/summarize_thaiocr.py
```

Completed responses are checkpointed in `outputs/thaiocrbench/official-low/`. Resume an interrupted run using the same command and model configuration. Use a fresh output directory when changing inference settings.
