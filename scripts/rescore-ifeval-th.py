"""Audit both scoring protocols on cached, final-only Inkling responses."""

import argparse
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NLTK_DATA", str(ROOT / ".local/nltk_data"))
os.environ.setdefault("PYTHAINLP_DATA", str(ROOT / ".local/pythainlp"))
from langdetect import DetectorFactory
from pythainlp import sent_tokenize

DetectorFactory.seed = 0
random.seed(0)
thai = import_module("evalscope.benchmarks.ifeval-th.instructions_util")
rules = import_module("evalscope.benchmarks.ifeval-th.utils")
english = import_module("evalscope.benchmarks.ifeval.instructions_util")


def preflight():
    sample = "แมวเดินไปกินข้าว เขากลับบ้านแล้วไปอาบน้ำ"
    if len(sent_tokenize(sample)) != 2 or thai.count_sentences(sample) != 2 or thai.count_words(sample) < 5:
        raise RuntimeError("Thai word/sentence tokenization failed its known-answer check")


def evaluate(inp, answer):
    return {name: fn(inp, answer).follow_instruction_list for name, fn in
            [("strict", rules.test_instruction_following_strict), ("loose", rules.test_instruction_following_loose)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    preflight()
    if args.preflight:
        return
    src = ROOT / "outputs/inkling-full/ifeval-th/reviews/inkling-2-mini/ifeval-th_default.jsonl"
    if not src.exists():
        src = ROOT / "outputs/inkling-full/ifeval-th-crf/reviews/inkling-2-mini/ifeval-th_default.jsonl"
    out = ROOT / "outputs/thai-detail/inkling-2-mini-ud-q4-k-m/ifeval-rescore.json"
    rows = []
    for r in sorted(map(json.loads, src.read_text().splitlines()), key=lambda x: x["index"]):
        score = r["sample_score"]["score"]
        m = r["sample_score"]["sample_metadata"]
        answer = score["extracted_prediction"]
        inp = rules.InputExample(key=r["index"], **m)
        native = evaluate(inp, answer)
        with patch.object(thai, "count_words", english.count_words), patch.object(thai, "count_sentences", english.count_sentences):
            legacy = evaluate(inp, answer)
        lengths = []
        for pos, (rule, kwargs) in enumerate(zip(inp.instruction_id_list, inp.kwargs)):
            if rule == "length_constraints:number_sentences" or rule == "length_constraints:number_words":
                sentences = rule.endswith("sentences")
                lengths.append({"position": pos, "relation": kwargs["relation"],
                                "threshold": kwargs["num_sentences" if sentences else "num_words"],
                                "observed": (thai.count_sentences(answer) if sentences else thai.count_words(answer)) if answer.strip() else 0})
        rows.append({"index": r["index"], "instructions": inp.instruction_id_list, "thai": native, "length_checks": lengths,
                     "english_counters": legacy, "old_strict": score["metadata"]["strict_results"],
                     "old_loose": score["metadata"]["loose_results"]})
    if len(rows) != 215 or len({r["index"] for r in rows}) != 215:
        raise ValueError("Expected the complete 215-prompt run")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"versions": {p: version(p) for p in ("pythainlp", "python-crfsuite", "langdetect", "nltk")},
                               "cases": rows}, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(out)
    for key in ("thai", "english_counters"):
        print(key, {m: sum(all(r[key][m]) for r in rows) for m in ("strict", "loose")}, "/ 215")


if __name__ == "__main__":
    main()
