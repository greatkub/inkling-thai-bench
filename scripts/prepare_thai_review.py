"""Export randomized, anonymous MT dialogues for native speakers to rate."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from thai_detail import MT_FILE, MT_SHA, ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="One or two completed mtbench directories")
    parser.add_argument("--out", type=Path, required=True, help="Use a new directory for each review round")
    parser.add_argument("--seed", type=int, default=17403)
    args = parser.parse_args()
    if len(args.runs) not in (1, 2) or len({p.resolve() for p in args.runs}) != len(args.runs):
        parser.error("Supply one or two distinct candidate runs")
    if hashlib.sha256(MT_FILE.read_bytes()).hexdigest() != MT_SHA:
        raise ValueError("Unexpected MT-Bench Thai source")
    questions = json.loads(MT_FILE.read_text())
    for folder in args.runs:
        if json.loads((folder/"run.json").read_text())["data_sha256"] != MT_SHA:
            raise ValueError(f"Incompatible dataset in {folder}")
    rng = random.Random(args.seed)
    rng.shuffle(questions)
    form, key = [], []
    for i, q in enumerate(questions, 1):
        order = args.runs.copy()
        rng.shuffle(order)
        candidates = {}
        identity = {}
        for label, folder in zip("AB", order):
            pred = [json.loads((folder / f"{q['question_id']:02d}-{t}.json").read_text()) for t in (1, 2)]
            if [p["messages"][-1]["content"] for p in pred] != q["turns"] or pred[1]["messages"][1]["content"] != pred[0]["answer"]:
                raise ValueError(f"Dialogue mismatch in {folder}")
            candidates[label] = {"answers": [p["answer"] for p in pred],
                                 "ratings": [{"correctness": None, "adherence": None, "thai": None},
                                             {"correctness": None, "adherence": None, "thai": None, "continuity": None}]}
            identity[label] = json.loads((folder/"run.json").read_text())["model"]
        form.append({"case": i, "prompts": q["turns"], "candidates": candidates, "comment": "",
                     **({"preferred": None} if len(order) == 2 else {})})
        key.append({"case": i, "question_id": q["question_id"], "models": identity})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"form.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in form))
    write_json(args.out/"organizer-key.json", key)


if __name__ == "__main__":
    main()
