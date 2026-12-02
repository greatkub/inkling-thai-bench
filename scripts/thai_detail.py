"""Generate MT-Bench Thai conversations and closed-book Thai recall predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MT_FILE = ROOT / ".local/datasets/mt_bench_thai_full.json"
MT_SHA = "47d13a841c0e7f0653d362bebf52660b4ad31e358003283779921e37799f1dd9"
FACT_FILE = ROOT / "benchmarks/thai-recall-v1.json"
SHORT = "ตอบเฉพาะคำตอบสั้น ๆ เป็นภาษาไทย ไม่ต้องอธิบาย"


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def complete(url, body):
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=420) as response:
                result = json.load(response)
            choice = result["choices"][0]
            return {"answer": choice["message"].get("content") or "",
                    "finish": choice["finish_reason"], "usage": result.get("usage"), "served_model": result["model"]}
        except (HTTPError, URLError, TimeoutError, ConnectionError) as error:
            if (isinstance(error, HTTPError) and error.code < 500 and error.code != 429) or attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["mtbench", "recall"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:11437/v1/chat/completions")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/thai-detail")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+", args.model) or args.model in (".", ".."):
        parser.error("Use a filename-safe model alias.")
    mt = args.task == "mtbench"
    source = MT_FILE if mt else FACT_FILE
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if mt and sha != MT_SHA:
        raise ValueError("Unexpected MT-Bench Thai dataset digest")
    rows = json.loads(source.read_text())
    out = args.output / args.model / args.task
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = {"protocol": 1, "task": args.task, "model": args.model, "data_sha256": sha,
              "max_tokens": 2048 if mt else 1024, "seed": 42,
              "temperature": "dataset per category" if mt else 0, "reasoning_effort": "low",
              "recall_instruction": None if mt else SHORT, "url": args.url}
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(f"Conflicting configuration in {out}")
    write_json(manifest, config)

    def generate(row):
        key = row["question_id"] if mt else row["id"]
        prompts = row["turns"] if mt else row["questions"] + [
            "ใช้ข้อมูลต่อไปนี้ตอบคำถาม\n" + row["passage"] + "\nคำถาม: " + q for q in row["questions"]
        ]
        messages = []
        for i, prompt in enumerate(prompts, 1):
            if not mt:
                messages = []
                prompt = SHORT + "\n" + prompt
            messages.append({"role": "user", "content": prompt})
            path = out / f"{key:02d}-{i}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["messages"] != messages:
                    raise ValueError(f"Context mismatch in {path}")
            else:
                temp = row["generation_kwargs"]["temperature"] if mt else 0
                body = {"model": args.model, "messages": messages, "temperature": temp,
                        "max_tokens": config["max_tokens"], "reasoning_effort": "low", "seed": 42}
                saved = {"id": key, "turn": i, "category": row["category"], "messages": messages,
                         "temperature": temp, **complete(args.url, body)}
                if saved["served_model"] != args.model or saved["finish"] not in ("stop", "length"):
                    raise ValueError(f"Unexpected model or finish reason for {key} turn {i}")
                write_json(path, saved)
                print(f"{args.task} {key:02d}-{i} {saved['finish']}", flush=True)
            if saved["served_model"] != args.model:
                raise ValueError(f"Cached answer from a different model in {path}")
            messages.append({"role": "assistant", "content": saved["answer"]})

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(generate, rows))
    print(f"Completed {args.task}: {len(rows)} cases", flush=True)


if __name__ == "__main__":
    main()
