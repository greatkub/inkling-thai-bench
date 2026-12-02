"""Publish score-only artifacts after a complete ThaiOCRBench run."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import argparse
import json
import math

from thaiocr import OUT, UPSTREAM, save


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["type"]].append(row)
    tasks = {}
    for task, items in sorted(groups.items()):
        tasks[task] = {
            "n": len(items), "mean_score": fmean(r["score"] for r in items),
            "length_limited": sum(r["finish_reason"] == "length" for r in items),
            "empty_final": sum(not r["predict"].strip() for r in items),
        }
    return {"n": len(rows), "macro_mean": fmean(v["mean_score"] for v in tasks.values()),
            "item_mean": fmean(r["score"] for r in rows), "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Write the validated smoke report only")
    args = parser.parse_args()
    smoke = json.loads((OUT / "smoke-scored.json").read_text())
    gate = json.loads((OUT / "smoke-validated.json").read_text())
    controls = json.loads((OUT / "image-controls.json").read_text())
    reference = json.loads((UPSTREAM / "res_folder/qwen2_5_vl_72b_v3_1.json").read_text())
    upstream = {r["id"]: r for r in reference}
    if len(smoke) != 26 or set(gate["ids"]) != {r["id"] for r in smoke}:
        raise ValueError("Incomplete smoke set")
    if len(controls) != 2 or any(r["expected"] not in r["answer"] for r in controls):
        raise ValueError("Image controls incomplete")
    if len({r["type"] for r in smoke}) != 13 or set(Counter(r["type"] for r in smoke).values()) != {2}:
        raise ValueError("Unexpected smoke sample distribution")
    report = Path("reports/thaiocrbench")
    report.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        summary = summarize(smoke)
        save(report / "smoke.json", {**summary, "ids": gate["ids"], "image_controls": controls,
                                     "reference_scores_checked": gate["reference_scores_checked"]})
        lines = ["# Inkling 2 Mini on ThaiOCRBench", "",
                 "The 26-item smoke test passed. Two different control images produced the two expected codes "
                 "under the same prompt. All 26 upstream reference scores reproduced within 1e-8. "
                 "The table covers two examples per task and serves as a pipeline check. Full-run scores are pending.",
                 "", "| Task | Smoke items | Mean score |", "|---|---:|---:|"]
        for task, item in summary["tasks"].items():
            lines.append(f"| {task} | {item['n']} | {item['mean_score']:.2%} |")
        lines.extend(["", "[Smoke scores, IDs and controls](smoke.json) · [Reproduction instructions](../../README.md#thaiocrbench-image-understanding)", ""])
        (report / "README.md").write_text("\n".join(lines))
        return
    full = json.loads((OUT / "full-scored.json").read_text())
    by_id = {r["id"]: r for r in full}
    if len(full) != 2808 or len(by_id) != 2808 or set(by_id) != set(upstream):
        raise ValueError("Incomplete full split")
    for r in full:
        ref = upstream[r["id"]]
        if any(r[k] != ref[k] for k in ("question", "answers", "type")):
            raise ValueError(f"Mismatch with upstream metadata on {r['id']}")
        if r["finish_reason"] not in {"stop", "length"} or not 0 <= r["score"] <= 1:
            raise ValueError(f"Invalid result for {r['id']}")
    for r in smoke:
        if r["predict"] != by_id[r["id"]]["predict"] or not math.isclose(r["score"], by_id[r["id"]]["score"]):
            raise ValueError("Smoke/full result mismatch")
    scores = {"model": "Inkling-2-Mini-UD-Q4_K_M", "dataset_revision": "ca610d1ab33059e721251137ab1f19f936b87648",
              "scorer_revision": "f10059350d76170a363566b25160b2464b256333",
              "smoke": summarize(smoke), "full": summarize(full),
              "reference_scores_checked": gate["reference_scores_checked"],
              "image_controls_passed": len(controls)}
    save(report / "scores.json", scores)
    smoke_ids = set(gate["ids"])
    with (report / "item-scores.jsonl").open("w") as handle:
        for r in full:
            item = {k: r[k] for k in ("id", "type", "sha256_image", "score", "finish_reason")}
            item.update(smoke=r["id"] in smoke_ids, empty_final=not r["predict"].strip(),
                        prompt_tokens=r["usage"]["prompt_tokens"], completion_tokens=r["usage"]["completion_tokens"])
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    summary = scores["full"]
    text = ["# Inkling 2 Mini on ThaiOCRBench", "",
            f"**{summary['macro_mean']:.2%}** across 13 equally weighted tasks. "
            f"The mean over all 2,808 items is **{summary['item_mean']:.2%}**. "
            "Each item receives its task-specific score on a 0–1 scale. Percentages below show mean scores.",
            "", "| Task | Full items | Full score | Smoke score (2 each) | Output limit reached | Empty final |",
            "|---|---:|---:|---:|---:|---:|"]
    for name, result in summary["tasks"].items():
        text.append(f"| {name} | {result['n']} | {result['mean_score']:.2%} | "
                    f"{scores['smoke']['tasks'][name]['mean_score']:.2%} | {result['length_limited']} | {result['empty_final']} |")
    text.extend(["", "## Method", "",
                 "Inkling 2 Mini UD-Q4_K_M and its BF16 projector ran locally with llama.cpp. "
                 "Each zero-shot request contained one original JPEG followed by the upstream Thai instruction. "
                 "We used greedy decoding, seed 42, low reasoning effort with a 512-token reasoning budget, "
                 "an 11,000-token completion cap and 24,576 context tokens per slot. The scorer received the final answer text. "
                 "All items count toward their task mean, including empty and length-limited outputs.",
                 "", "The smoke set contains the two lexicographically smallest IDs in each task. "
                 "Two additional images with different codes and an identical prompt verified the vision path. "
                 "All 26 published reference predictions reproduced their upstream scores within 1e-8. "
                 "The full evaluation reused the 26 smoke responses and added 2,782 responses.",
                 "", "Scoring follows the pinned upstream evaluator. The Thai page, region and handwriting tasks use the mean of BLEU, METEOR, token-set F-measure and normalized edit similarity. "
                 "Table and chart parsing use TEDS. Document parsing uses the upstream document-tree metric. "
                 "Key information extraction and mapping use key-value F1. Text recognition, classification and visual question answering use the upstream VQA matcher. "
                 "For long pages, the adapter computes the same unit-cost character edit distance with Levenshtein. It parses stringified dictionaries as Python literals.",
                 "", "For cross-model comparisons, match the split, prompts, scoring revision and averaging convention. "
                 "Quantization, image preprocessing, reasoning settings and decoding budgets can affect the results.",
                 "", "[Per-item scores](item-scores.jsonl) · [Machine-readable summary](scores.json) · "
                 "[Dataset](https://huggingface.co/datasets/typhoon-ai/ThaiOCRBench/tree/ca610d1ab33059e721251137ab1f19f936b87648) · "
                 "[Upstream evaluator](https://github.com/scbdatax/ThaiOCRBench/tree/f10059350d76170a363566b25160b2464b256333) · "
                 "[ThaiOCRBench paper](https://arxiv.org/abs/2511.04479)", ""])
    (report / "README.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
