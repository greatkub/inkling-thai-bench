"""Run the pinned ThaiOCRBench split on the local Inkling vision server."""
import argparse
import ast
import base64
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

DATA = Path(".local/datasets/thaiocrbench/data")
UPSTREAM = Path(".local/ThaiOCRBench")
OUT = Path("outputs/thaiocrbench/official-low")
MODEL = "inkling-2-mini-ud-q4-k-m"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def complete(image, question):
    uri = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    content = [{"type": "image_url", "image_url": {"url": uri}},
               {"type": "text", "text": question}]
    payload = {"model": MODEL, "messages": [{"role": "user", "content": content}],
               "temperature": 0, "seed": 42, "reasoning_effort": "low", "max_tokens": 11000}
    request = Request(os.environ["INKLING_API_URL"], data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1800) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if result["model"] != MODEL or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError("Unexpected model or finish reason")
    answer = choice["message"]["content"]
    if not isinstance(answer, str):
        raise ValueError("No final answer field")
    return answer, result["usage"], choice["finish_reason"]


def check_images():
    checks = []
    prompt = "อ่านข้อความภาษาอังกฤษและตัวเลขบนภาพ ตอบเฉพาะรหัสในภาพ"
    for code in ("R7K42", "B9N36"):
        image = Image.new("RGB", (460, 150), "white")
        ImageDraw.Draw(image).text((24, 17), code, font=ImageFont.load_default(size=90), fill="black")
        data = BytesIO()
        image.save(data, format="JPEG")
        answer, usage, finish = complete(data.getvalue(), prompt)
        checks.append({"expected": code, "answer": answer, "usage": usage, "finish": finish})
        save(OUT / "image-controls.json", checks)
        if answer.strip() != code or finish != "stop":
            raise ValueError(f"Image control failed for {code}")
    print("Both image controls passed", flush=True)


def infer(row):
    image = row["image"]["bytes"]
    if not image.startswith(b"\xff\xd8\xff"):
        raise ValueError(f"Invalid JPEG for {row['Id']}")
    question = ("Instruction: " + row["question"].strip()
                + "\nตอบเฉพาะข้อความตามภาพตรง ๆ อย่างกระชับ โดยไม่ใส่คำอธิบายเพิ่มเติม")
    answer, usage, finish = complete(image, question)
    record = {"type": row["Task"], "id": row["Id"], "question": question,
              "answers": [row["answer"].strip()], "predict": answer,
              "sha256_image": sha256(image).hexdigest(), "usage": usage,
              "finish_reason": finish}
    save(OUT / "responses" / (row["Id"] + ".json"), record)
    return row["Id"]


def select(rows, mode):
    groups = defaultdict(list)
    for row in rows:
        groups[row["Task"]].append(row["Id"])
    if len(groups) != 13 or len(set(r["Id"] for r in rows)) != 2808 or len(rows) != 2808:
        raise ValueError("Unexpected split cardinality")
    if mode == "full":
        return {r["Id"] for r in rows}
    return {i for ids in groups.values() for i in sorted(ids)[:2]}


def score(records, name):
    os.environ.setdefault("PYTHAINLP_DATA", str(Path(".local/pythainlp").resolve()))
    os.environ.setdefault("NLTK_DATA", str(Path(".local/nltk_data").resolve()))
    sys.path.insert(0, str((UPSTREAM / "eval_scripts").resolve()))
    import TEDS_metric
    import eval as official
    import Levenshtein
    import nltk
    # The metric uses default unit-cost Unicode edit distance. The compiled
    # implementation also handles pages longer than NLTK's input-length cap.
    nltk.edit_distance = Levenshtein.distance
    # Parse stringified dictionaries without executing model-generated expressions.
    TEDS_metric.eval = ast.literal_eval
    input_file = OUT / (name + "-input.json")
    scored_file = OUT / (name + "-scored.json")
    save(input_file, records)
    official.process_predictions(input_file, scored_file)
    scored = json.loads(scored_file.read_text())
    if len(scored) != len(records) or any(not 0 <= r["score"] <= 1 for r in scored):
        raise ValueError("Incomplete or invalid scores")
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full"])
    args = parser.parse_args()
    (OUT / "responses").mkdir(parents=True, exist_ok=True)
    shards = sorted(DATA.glob("test-*.parquet"))
    rows = [r for p in shards for r in pq.read_table(p, columns=["Id", "Task"]).to_pylist()]
    wanted = select(rows, args.mode)
    if args.mode == "full":
        gate = json.loads((OUT / "smoke-validated.json").read_text())
        if set(gate["ids"]) != select(rows, "smoke") or gate["reference_scores_checked"] != 26:
            raise ValueError("Smoke validation does not match the full run")
    pending = wanted - {p.stem for p in (OUT / "responses").glob("*.json")}
    completed = len(wanted) - len(pending)
    print(f"{len(wanted)} selected, {completed} cached", flush=True)
    if args.mode == "smoke":
        check_images()
    workers = int(os.environ["INKLING_BATCH_SIZE"])
    jobs = (r for shard in shards for batch in pq.ParquetFile(shard).iter_batches(batch_size=8)
            for r in batch.to_pylist() if r["Id"] in pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight = set()
        while True:
            while len(in_flight) < 2 * workers:
                row = next(jobs, None)
                if row is None:
                    break
                in_flight.add(pool.submit(infer, row))
            if not in_flight:
                break
            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                item = future.result()
                completed += 1
                if args.mode == "smoke" or completed % 50 == 0:
                    print(f"{completed}/{len(wanted)} {item}", flush=True)
    records = [json.loads((OUT / "responses" / (r["Id"] + ".json")).read_text())
               for r in rows if r["Id"] in wanted]
    if args.mode == "smoke":
        references = json.loads((UPSTREAM / "res_folder/qwen2_5_vl_72b_v3_1.json").read_text())
        controls = [r for r in references if r["id"] in wanted]
        expected = {r["id"]: r.pop("score") for r in controls}
        if set(expected) != wanted:
            raise ValueError("Reference ID mismatch")
        rescored = score(controls, "reference")
        for r in rescored:
            if not math.isclose(r["score"], expected[r["id"]], abs_tol=1e-8):
                raise ValueError(f"Reference score mismatch for {r['id']}: {r['score']} vs {expected[r['id']]}")
    scored = score(records, args.mode)
    if args.mode == "smoke":
        recognition = [r for r in scored if r["type"] == "Text recognition"]
        if not any(r["score"] > 0 and r["predict"].strip() for r in recognition):
            raise ValueError("No positive reading evidence on smoke text recognition rows")
        save(OUT / "smoke-validated.json", {"ids": sorted(wanted), "reference_scores_checked": len(controls)})
    print(Counter(r["finish_reason"] for r in records), flush=True)


if __name__ == "__main__":
    main()
