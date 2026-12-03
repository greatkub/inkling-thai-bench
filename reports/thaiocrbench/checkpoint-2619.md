# ThaiOCRBench checkpoint

Inkling 2 Mini paused on 2026-12-03 15:45 +07 with **2,619 of 2,808 responses saved (93.27%)**. The remaining 189 images span 12 tasks. Each saved record matches the pinned dataset ID, task, prompt, reference answer and source image SHA-256.

The 26 smoke responses are included in the saved count. Their macro mean was **69.59/100**, with two examples per task. The full-set score will be available after the remaining images have responses and all 2,808 items are scored.

| Task | Saved | Remaining | Total |
|---|---:|---:|---:|
| Chart parsing | 197 | 3 | 200 |
| Cognition VQA | 198 | 19 | 217 |
| Diagram VQA | 196 | 8 | 204 |
| Document classification | 210 | 5 | 215 |
| Document parsing | 200 | 11 | 211 |
| Fine-grained text recognition | 206 | 0 | 206 |
| Full-page OCR | 178 | 19 | 197 |
| Handwritten content extraction | 178 | 31 | 209 |
| Infographics | 204 | 9 | 213 |
| Key information extraction | 200 | 1 | 201 |
| Key information mapping | 202 | 7 | 209 |
| Table parsing | 186 | 7 | 193 |
| Text recognition | 264 | 69 | 333 |
| **All tasks** | **2,619** | **189** | **2,808** |

Among saved responses, 78 reached the output limit and 39 had an empty final answer. Both are counted as completed inference and will go through the scorer. [Remaining IDs by task](checkpoint-2619.json) · [Validated smoke scores](smoke.json)

## Resume on the original machine

From the repository root, use the existing model and checkpoint directory. The full runner skips saved IDs, processes the remaining images and runs the pinned scorer over the complete split. The summary command validates coverage and writes the full report and item scores for publication.

```bash
bash scripts/run-inkling-full.sh thaiocr-full
.venv/bin/python scripts/summarize_thaiocr.py
```

## Resume from a fresh clone

Follow the environment and model setup in the [repository README](../../README.md#thaiocrbench-image-understanding), then restore the private archive from the original machine. GitHub contains the progress manifest and smoke results. The generated responses and validation files are in the private archive.

Archive on the original machine: `outputs/thaiocrbench/resume-2619.tar.gz`

```bash
echo '5225a01bd64510aa681ae36c1964a54e023eabb1d5791d77dc8d5a8daebec40c  resume-2619.tar.gz' | shasum -a 256 -c -
mkdir -p outputs/thaiocrbench/official-low
tar -xzf resume-2619.tar.gz -C outputs/thaiocrbench/official-low
```

Run the two resume commands above. Starting from this checkpoint, the runner should report `2808 selected, 2619 cached`.
