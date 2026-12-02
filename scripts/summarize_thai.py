"""Build the comparison data and item-level score index from the four complete suites."""
from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import unicodedata

import pyarrow.parquet as pq
from thai_detail import ROOT, MT_FILE, MT_SHA, FACT_FILE, write_json

TARGET = "inkling-2-mini-ud-q4-k-m"
BASE = ROOT / "outputs/thai-detail" / TARGET
FULL = ROOT / "outputs/inkling-full"
REPORT = ROOT / "reports/inkling-thai"
PAPER = "https://iapp.co.th/en/whitepapers/openthai2p0-benchmark-2026.pdf"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def score(values):
    values = list(values)
    n = len(values)
    if not n or not all(x in (0, 1) for x in values):
        raise ValueError("Expected non-empty binary results")
    k = int(sum(values))
    return {"correct": k, "n": n, "pct": round(100 * k / n, 2)}


def interval(result):
    n = result["n"]
    p = result["correct"] / n
    z = 1.95996398454
    den = 1 + z*z/n
    middle = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [round(100*(middle-half), 2), round(100*(middle+half), 2)]


def check_files(folder, expected):
    actual = {p.name for p in folder.glob('[0-9]*.json')}
    if actual != expected:
        raise ValueError(f"{folder}: missing {sorted(expected-actual)[:5]}, unexpected {sorted(actual-expected)[:5]}")


def original_ifeval():
    audit = read(BASE / "ifeval-rescore.json")
    cases = audit["cases"]
    reviews = {r["index"]: r for r in lines(FULL / "ifeval-th-crf/reviews/inkling-2-mini/ifeval-th_default.jsonl")}
    if len(reviews) != len(cases) or len(cases) != 215:
        raise ValueError("Incomplete IFEval results")
    by_rule = defaultdict(list)
    for r in cases:
        for mode in ("strict", "loose"):
            vals = r["thai"][mode]
            if reviews[r["index"]]["sample_score"]["score"]["metadata"][mode+"_results"] != vals or len(vals) != len(r["instructions"]):
                raise ValueError(f"Chinda/independent rescoring mismatch: {r['index']}")
        for key, strict, loose in zip(r["instructions"], r["thai"]["strict"], r["thai"]["loose"]):
            by_rule[key].append((strict, loose))
    summary = {"versions": audit["versions"], "constraints": {}, "protocols": {}}
    for protocol in ("thai", "english_counters"):
        m = {}
        for mode in ("strict", "loose"):
            m["prompt_" + mode] = score(all(r[protocol][mode]) for r in cases)
            m["micro_instruction_" + mode] = score(x for r in cases for x in r[protocol][mode])
            m["mean_prompt_instruction_" + mode] = round(100*statistics.mean(statistics.mean(r[protocol][mode]) for r in cases), 2)
        summary["protocols"][protocol] = m
    summary["constraints"] = {k: {"strict": score(s for s, _ in v), "loose": score(l for _, l in v)} for k, v in sorted(by_rule.items())}
    return summary, cases


def original_exams():
    review = lines(FULL / "openthaieval/reviews/inkling-2-mini/openthaieval_all.jsonl")
    raw = pq.read_table(ROOT / ".local/datasets/openthaieval/data/test.parquet").to_pylist()
    by_id = {x["sample_score"]["sample_metadata"]["item_id"]: x for x in review}
    eligible = [x for x in raw if x["isAnswerable"] and x["isMultipleChoice"] and x["isSingleChoiceSolution"]]
    if len(review) != 1169 or len(by_id) != 1169 or {x["item_id"] for x in eligible} != set(by_id):
        raise ValueError("The published subset must use the pinned dataset's physical order")
    groups = defaultdict(list)
    cases = []
    first500 = {r["item_id"] for r in raw[:500]}
    for row in eligible:
        key = row["item_id"]
        r = by_id[key]["sample_score"]["score"]
        ok = int(r["value"]["acc"])
        exam = row["exam_type"]
        image = row["requires_image"]
        groups["all"].append(ok)
        groups["image" if image else "text"].append(ok)
        groups["exam/" + exam].append(ok)
        native = (exam.startswith("onet_") and not exam.endswith("_english")) or exam in ("a_level", "tgat", "tpat1")
        if native:
            groups["national"].append(ok)
            if not image:
                groups["national_text"].append(ok)
        if key in first500:
            answer = r["prediction"] or ""
            extracted = re.search(r"(?:คำตอบที่ถูกต้องคือ|the correct answer is)\s*[:：]?\s*\(([1-9])\)", answer, re.I)
            parens = re.findall(r"\(([1-9])\)", answer)
            option = extracted.group(1) if extracted else (parens[0] if len(parens) == 1 else None)
            if (option == str(row["answer_key"])) != bool(ok):
                raise ValueError(f"Extraction scores disagree on {key}")
            groups["release500"].append(ok)
            subset = "national" if native else ("IC" if exam == "investment_consult" else "translated")
            groups["release500/" + subset].append(ok)
        cases.append({"item_id": key, "exam": exam, "image": image, "correct": bool(ok), "in_release500": key in first500})
    if len(groups["release500"]) != 500 or len(groups["national_text"]) != 443:
        raise ValueError("Exam protocol counts are inconsistent")
    return {k: score(v) for k, v in sorted(groups.items())}, cases


def dataset_native(original):
    folder = FULL/"ifeval-th-native"
    rows = lines(folder/"reviews/inkling-2-mini/ifeval-th_default.jsonl")
    gold = lines(ROOT/".local/datasets/ifeval-th/ifeval_th.jsonl")
    by_index = {r["index"]:r for r in original}
    if len(rows) != len(gold) or {r["index"] for r in rows} != set(range(215)):
        raise ValueError("Native prompt run incomplete")
    comparison = defaultdict(int)
    by_rule = defaultdict(list)
    counts = defaultdict(list)
    cases = []
    for row in sorted(rows,key=lambda r:r["index"]):
        idx = row["index"]
        s = row["sample_score"]
        if row["input"].removeprefix("**User**:").strip() != gold[idx]["prompt"].strip():
            raise ValueError(f"User input differs from raw dataset at {idx}")
        if s["sample_metadata"]["instruction_id_list"] != by_index[idx]["instructions"]:
            raise ValueError(f"Mismatched instructions at {idx}")
        m = s["score"]["metadata"]
        case = {"index":idx, "instructions":by_index[idx]["instructions"]}
        for mode in ("strict","loose"):
            values = m[mode+"_results"]
            if len(values) != len(case["instructions"]):
                raise ValueError(f"Incomplete {mode} evaluation at {idx}")
            counts["prompt_"+mode].append(all(values))
            counts["micro_instruction_"+mode].extend(values)
            case[mode] = values
        before,after = all(by_index[idx]["thai"]["strict"]),all(case["strict"])
        comparison[f"{int(before)}_to_{int(after)}"] += 1
        for name,ok in zip(case["instructions"],case["strict"]):
            by_rule[name].append(ok)
        cases.append(case)
    preds = lines(folder/"predictions/inkling-2-mini/ifeval-th_default.jsonl")
    if len(preds) != 215 or len({p["index"] for p in preds}) != 215 or any(p["model_output"].get("error") for p in preds):
        raise ValueError("Native prompt predictions failed validation")
    health = {"empty":sum(not row["sample_score"]["score"]["extracted_prediction"].strip() for row in rows),
              "length":sum(p["model_output"]["choices"][0]["stop_reason"]=="max_tokens" for p in preds)}
    return {"metrics":{k:score(v) for k,v in counts.items()}, "paired_strict":dict(comparison),
            "strict_constraints":{k:score(v) for k,v in by_rule.items()}, "health":health}, cases


def normalize(text):
    text = unicodedata.normalize("NFC", text).translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    return re.sub(r"\s+", "", text).strip(' .!?*_"\'“”‘’ฯ')


def recall(base=BASE):
    rows = read(FACT_FILE)
    folder = base / "recall"
    if read(folder / "run.json")["data_sha256"] != hashlib.sha256(FACT_FILE.read_bytes()).hexdigest():
        raise ValueError("Recall questions differ from generation inputs")
    check_files(folder, {f"{r['id']:02d}-{t}.json" for r in rows for t in range(1, 7)})
    groups = defaultdict(lambda: defaultdict(list))
    cases = []
    for row in rows:
        cat = row["category"]
        aliases = set(map(normalize, row["answers"]))
        flags = []
        for t in range(1, 7):
            v = read(folder / f"{row['id']:02d}-{t}.json")
            if v["id"] != row["id"] or v["turn"] != t or v["served_model"] != base.name:
                raise ValueError(f"Recall identity mismatch for {row['id']} turn {t}")
            ok = normalize(v["answer"]) in aliases
            flags.append(ok)
            cases.append({"id": row["id"], "category": cat, "form": (t-1)%3+1, "grounded": t>3, "correct": ok,
                          "answer": v["answer"], "aliases": row["answers"], "finish": v["finish"]})
        for group in ("all", cat):
            for name, parts in (("closed", flags[:3]), ("grounded", flags[3:])):
                groups[group][name].extend(parts)
                groups[group][name+"_all3"].append(all(parts))
    paired = defaultdict(int)
    for chunk in range(0, len(cases), 6):
        vals = cases[chunk:chunk+6]
        for i in range(3):
            paired[f"{int(vals[i]['correct'])}_to_{int(vals[i+3]['correct'])}"] += 1
    return {"by_category": {k: {m: score(b) for m,b in d.items()} for k,d in groups.items()},
            "paired_closed_to_grounded": dict(paired)}, cases


def mtbench(base=BASE):
    rows = read(MT_FILE)
    if hashlib.sha256(MT_FILE.read_bytes()).hexdigest() != MT_SHA:
        raise ValueError("MT-Bench source changed")
    check_files(base/"mtbench", {f"{r['question_id']:02d}-{t}.json" for r in rows for t in (1,2)})
    check_files(base/"mtbench-judge", {f"{r['question_id']:02d}.json" for r in rows})
    grouped = defaultdict(lambda: defaultdict(list))
    cases = []
    for row in rows:
        key = row["question_id"]
        grade = read(base / "mtbench-judge" / f"{key:02d}.json")
        pred = [read(base / "mtbench" / f"{key:02d}-{t}.json") for t in (1, 2)]
        if grade["id"] != key or any(p["id"] != key or p["turn"] != t or p["served_model"] != base.name for t,p in enumerate(pred,1)):
            raise ValueError(f"MT-Bench identity mismatch at {key}")
        if pred[1]["messages"] != [{"role":"user","content":row["turns"][0]}, {"role":"assistant","content":pred[0]["answer"]}, {"role":"user","content":row["turns"][1]}]:
            raise ValueError(f"Dialogue history mismatch at {key}")
        payload = {"requests":row["turns"], "candidate_answers":[p["answer"] for p in pred], "reference_answers":row.get("reference") or []}
        digest = hashlib.sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest()
        if digest != grade["input_sha256"]:
            raise ValueError(f"Judge received different answers at {key}")
        for t, p in enumerate(pred,1):
            g = grade["grades"][f"turn{t}"]
            for group in ["all", f"turn{t}", row["category"]]:
                for field in ("correctness", "adherence", "thai", "continuity"):
                    if g.get(field) is not None:
                        grouped[group][field].append(g[field])
            cases.append({"id":key, "turn":t, "category":row["category"], "answer":p["answer"], "grade":g,
                          "finish":p["finish"], "empty":not bool(p["answer"].strip())})
    return {group: {m: {"n":len(b),"mean":round(statistics.mean(b),3)} for m,b in fields.items()}
            for group,fields in grouped.items()}, cases


def comparisons(ifeval, exams):
    release = "https://openthai.ai/en/leaderboard/"
    def row(metric, inkling, v0, v3, typhoon, qwen, scope, sources):
        return {"metric":metric, "inkling":inkling, "openthai_2.0.0":v0, "openthai_2.0.3":v3,
                "typhoon_2.5_30b_a3b":typhoon, "qwen3.8_27b":qwen, "comparability":scope, "sources":sources}
    return [
        row("OpenThaiEval release 500", exams["release500"], 84.2,86.0,74.2,82.0,
            "Matched dataset slice. Inkling used separate local serving and included 19 figures.", [PAPER,release]),
        row("Release 265 translated text items", exams["release500/translated"],89.1,90.2,87.9,None,
            "Matched text subset and single-choice scoring. Inference settings differ.",[PAPER]),
        row("Release 210 Thai exam items", exams["release500/national"],78.1,80.5,58.6,None,
            "Matched exam items. Figure delivery in the external run is unverified.",[PAPER]),
        row("Release 25 investment items", exams["release500/IC"],84.0,88.0,60.0,None,
            "Matched single-choice items. Small sample, serving differs.",[PAPER]),
        row("443 Thai national text items",exams["national_text"],None,83.1,None,None,
            "Matched eligible text exams against OpenThai production. Token budget differs.",[PAPER]),
        row("IFEval-TH strict, Thai counters",ifeval["protocols"]["thai"]["prompt_strict"],77.2,80.0,None,None,
            "215 prompts, Thai-aware rescoring. Separate generations, scorer-version equivalence unverified.",[PAPER]),
        row("IFEval-TH strict, English counters",ifeval["protocols"]["english_counters"]["prompt_strict"],79.5,None,74.9,77.2,
            "Sensitivity check only. Release score table and later audit of release outputs differ.",[release,PAPER]),
    ]


def appendix(summary):
    text = ["# ผลรายด้านของ Inkling 2 Mini", "",
            "ตัวเลขเศษส่วนแสดงจำนวนที่ผ่านต่อจำนวนที่วัด คะแนนบทสนทนาเป็นค่าเฉลี่ยจากผู้ประเมิน Qwen บนสเกล 1–5", ""]
    def binary(v):
        return f"{v['correct']}/{v['n']} ({v['pct']:.2f}%)"
    def table(title, headers, rows):
        text.extend([f"## {title}", "", "| " + " | ".join(headers) + " |", "|"+"---|"*len(headers)])
        text.extend("| "+" | ".join(str(x) for x in row)+" |" for row in rows)
        text.append("")
    ex = summary["openthaieval"]
    table("OpenThaiEval รายวิชา", ["กลุ่มชุดข้อสอบ","ถูก / ทั้งหมด"], [(k.split("/")[1],binary(v)) for k,v in ex.items() if k.startswith("exam/")])
    rules = summary["ifeval"]["constraints"]
    native_rules = summary.get("ifeval_native", {}).get("strict_constraints", {})
    table("IFEval-TH รายเงื่อนไข", ["รหัสเงื่อนไขตาม dataset","Chinda strict","Chinda loose","โจทย์ต้นฉบับ strict"],
          [(k,binary(v["strict"]),binary(v["loose"]),binary(native_rules[k]) if k in native_rules else "—") for k,v in rules.items()])
    recall = summary["recall"]["by_category"]
    table("ความรู้ไทยตามหมวด", ["หมวด","ปิดหนังสือ","ถูกครบ 3 สำนวน","ให้ข้อความ","ถูกครบ 3 สำนวนเมื่อให้ข้อความ"],
          [(k,*(binary(v[m]) for m in ("closed","closed_all3","grounded","grounded_all3"))) for k,v in recall.items()])
    mt = summary["mtbench"]
    def mean(v,k):
        return f"{v[k]['mean']:.2f} (n={v[k]['n']})" if k in v else "—"
    table("คุณภาพบทสนทนาตามหมวดและรอบ", ["กลุ่ม","เนื้อหา","ตามคำสั่ง","ภาษาไทย","ความต่อเนื่องรอบสอง"],
          [(k,*(mean(v,m) for m in ("correctness","adherence","thai","continuity"))) for k,v in mt.items()])
    table("ช่วงความเชื่อมั่น 95% แบบ Wilson",["รายการ","ช่วง (%)"],[(k, f"{lo:.2f}–{hi:.2f}") for k,(lo,hi) in summary["wilson95"].items()])
    text.extend(["ช่วง Wilson เป็นค่าประมาณจากจำนวนข้อ โดยถือว่าข้อเป็นอิสระ การกระจุกตัวตามวิชาหรือชุดข้อสอบอาจทำให้ช่วงจริงกว้างขึ้น", ""])
    (REPORT/"breakdown.md").write_text("\n".join(text))


def compare_chinda(other):
    results = {}
    for suite, old_dir, dataset, subset in (("ifeval-th-native","ifeval-th-native","ifeval-th","default"),
                                             ("openthaieval","openthaieval","openthaieval","all"),
                                             ("openthaieval-text","openthaieval","openthaieval","all")):
        path = other/"chinda"/suite
        if not path.exists():
            results[suite] = {"status":"candidate suite not supplied"}
            continue
        filename = f"{dataset}_{subset}.jsonl"
        paths = [FULL/old_dir/"reviews/inkling-2-mini"/filename, path/"reviews"/other.name/filename]
        scores = []
        inputs = []
        for side, p in enumerate(paths):
            values, prompts = {}, {}
            for row in lines(p):
                s = row["sample_score"]
                if suite == "openthaieval-text" and s["sample_metadata"]["requires_image"]:
                    if side == 1:
                        raise ValueError("Unexpected figure in candidate text-only run")
                    continue
                key = s["sample_metadata"]["item_id"] if dataset == "openthaieval" else row["index"]
                if key in values:
                    raise ValueError(f"Duplicate {suite} ID in {p}")
                values[key] = s["score"]["value"]["acc" if dataset == "openthaieval" else "prompt_level_strict"]
                prompts[key] = hashlib.sha256(row["input"].encode()).hexdigest()
            scores.append(values)
            inputs.append(prompts)
        a,b = scores
        expected = {"ifeval-th-native":215, "openthaieval":1169, "openthaieval-text":1150}[suite]
        if inputs[0] != inputs[1] or len(a) != expected:
            raise ValueError(f"{suite}: evaluated prompts or eligible IDs differ")
        results[suite] = {TARGET:score(a.values()), other.name:score(b.values()),
                          "only_inkling_correct":sum(bool(a[k]) and not b[k] for k in a),
                          "only_candidate_correct":sum(bool(b[k]) and not a[k] for k in a)}
    return results


def compare_candidate(name):
    if not re.fullmatch(r"[\w.-]+", name) or name in (TARGET, ".", ".."):
        raise ValueError("Expected a distinct candidate alias")
    other = BASE.parent / name
    for suite in ("mtbench", "recall", "mtbench-judge"):
        manifests = [read(p / suite / "run.json") for p in (BASE, other)]
        if suite != "mtbench-judge":
            for cfg, expected_model in zip(manifests, (TARGET, name)):
                if cfg.pop("model") != expected_model:
                    raise ValueError("Unexpected candidate model")
                cfg.pop("url")
        if manifests[0] != manifests[1]:
            raise ValueError(f"Incompatible protocol for {suite}")
    r1, ca = recall()
    r2, cb = recall(other)
    m1, _ = mtbench()
    m2, _ = mtbench(other)
    paired = defaultdict(lambda: defaultdict(int))
    for a,b in zip(ca,cb,strict=True):
        if (a["id"],a["grounded"],a["form"]) != (b["id"],b["grounded"],b["form"]):
            raise ValueError("Recall item mismatch")
        winner = "tie" if a["correct"] == b["correct"] else (TARGET if a["correct"] else name)
        paired["grounded" if a["grounded"] else "closed"][winner] += 1
    path = BASE.parent/"comparisons"/f"{TARGET}_vs_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {TARGET: {"recall":r1,"mtbench":m1}, name: {"recall":r2,"mtbench":m2},
                      "paired_recall_items": dict(paired), "chinda":compare_chinda(other)})
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-model", help="Compare another completed run against Inkling under the same protocol.")
    parser.add_argument("--skip-native", action="store_true", help="Build the four-suite report without the extra raw-prompt IFEval run.")
    args = parser.parse_args()
    if args.compare_model:
        compare_candidate(args.compare_model)
        return
    ifeval, i_cases = original_ifeval()
    native, n_cases = ({}, []) if args.skip_native else dataset_native(i_cases)
    exams, e_cases = original_exams()
    facts, f_cases = recall()
    mt, m_cases = mtbench()
    REPORT.mkdir(parents=True, exist_ok=True)
    summary = {"target": TARGET, "ifeval":ifeval, "ifeval_native":native, "openthaieval":exams, "recall":facts, "mtbench":mt,
               "wilson95": {k:interval(v) for k,v in {"ifeval_prompt_strict":ifeval["protocols"]["thai"]["prompt_strict"],
                            "openthaieval_full":exams["all"], "exam_release500":exams["release500"],
                            "exam_figure":exams["image"]}.items()},
               "mt_health":{"empty":sum(x["empty"] for x in m_cases),"length":sum(x["finish"]=="length" for x in m_cases)},
               "recall_health":{"empty":sum(not x["answer"].strip() for x in f_cases),"length":sum(x["finish"]=="length" for x in f_cases)}}
    summary["comparisons_pct"] = comparisons(ifeval, exams)
    if native:
        summary["wilson95"]["ifeval_native_prompt_strict"] = interval(native["metrics"]["prompt_strict"])
    summary["protocol"] = {"mt_generation":read(BASE/"mtbench/run.json"), "mt_judge":read(BASE/"mtbench-judge/run.json"),
                           "recall_generation":read(BASE/"recall/run.json")}
    summary["protocol"]["environment"] = {
        "target_weights":"unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1",
        "target_quantization":"UD-Q4_K_M", "projector":"mmproj-BF16.gguf",
        "judge_weights":"unsloth/Qwen3.8-27B-GGUF@4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        "judge_quantization":"UD-Q4_K_M", "backend":"llama-server 52f6e0247 (Ollama 0.40.19)",
        "hardware":"Apple M5 Max, 36 GB", "context_per_target_slot":8192, "target_reasoning_budget":512,
        "target_slots":3, "recall_concurrency":"2 workers sharing Inkling with MT-Bench, then 3 on resume",
        "judge_slots":3, "judge_context_per_slot":12288,
        "chinda_revision":"30aa8968a7f707889580d91ea38c0d99cc3f0350 plus scripts/chinda-smoke.patch",
        "ifeval_dataset":"typhoon-ai/ifeval-th@59b075b8bbfe2943a934b9914a8d26e9b16b4168",
        "exam_dataset":"iapp/openthaieval@5041d2c382ccf5efa4dd0594842af04709552949",
        "mt_dataset":"ThaiLLM-Leaderboard/mt-bench-thai@d6d56093cfb358b4faaed34a466ec2b19715aea0",
        "chinda_generation":{"temperature":0,"max_tokens":4096,"reasoning_effort":"low"},
        "ifeval_prompt_conditions":["Chinda introduction formatted twice","verbatim dataset prompt"],
    }
    write_json(REPORT/"scores.json",summary)
    appendix(summary)
    with (REPORT/"item-scores.jsonl").open("w") as f:
        for suite,cases in (("ifeval-th",i_cases),("ifeval-th-native",n_cases),("openthaieval",e_cases),("mtbench-thai",m_cases),("thai-recall-v1",f_cases)):
            for row in cases: f.write(json.dumps({"suite":suite,**row},ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
