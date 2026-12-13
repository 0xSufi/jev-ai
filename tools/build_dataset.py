"""Build the unified corpus of recorded Jev answers.

Every record pairs a request in TypeSafe wire format with what the real Jev returned:

    {"id", "source", "group", "request", "jev_model", "split",
     "state": <json>, "question": {"type", "instructions", "criteria"},
     "target": {"p": [...]}            # distribution aligned with the criteria order
            or {"p_yes": x}            # noul
            or {"score": x}}           # score where only the expected level was published

Sources (all public):
  * typesafeAI/evalsafe-*            official eval runs of jev-1.13.0 (TypeSafe, Hugging Face)
  * SargeDev/jev-distill-corpus-v3   `yuri_v3` stream: distributions distilled from Jev 1.13
  * docs.typesafe.ai examples        recorded jev-1.14.0 answers (test only)

Splits are made per case/document, never per question, so a held-out state is never seen
in training.  Nothing here calls a model or the network.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

import pyarrow.parquet as pq


def bucket(key: str) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 15 else "val" if h < 22 else "train"


def probs_by_option(plist):
    return {p["option"]: float(p["probability"]) for p in plist}


def onet(base):
    rows = pq.read_table(os.path.join(base, "data", "run_results.parquet")).to_pylist()
    for r in rows:
        if r["model"]["name"] != "jev-1.13.0" or r["status"] != "ok":
            continue
        q = json.loads(r["question_json"])
        pred = r["prediction"]
        kind = r["kind"]
        if kind == "noul":
            lv = q["levels"]
            crit = {"true": lv[1]["description"], "false": lv[0]["description"]} if q.get("has_criteria") else None
            question = {"type": "noul", "instructions": q["instruction"]}
            if crit:
                question["criteria"] = crit
            if not pred["probabilities"]:
                continue
            target = {"p_yes": probs_by_option(pred["probabilities"])["true"]}
        elif kind == "choice":
            question = {"type": "choice", "instructions": q["instruction"],
                        "criteria": {c["name"]: c.get("description") for c in q["choices"]}}
            if not pred["probabilities"]:
                continue
            by = probs_by_option(pred["probabilities"])
            if set(by) != set(question["criteria"]):
                continue
            target = {"p": [by[n] for n in question["criteria"]]}
        else:
            levels = sorted(q["levels"], key=lambda x: x["value"])
            question = {"type": "score", "instructions": q["instruction"],
                        "criteria": [lvl["description"] for lvl in levels]}
            if pred["expected_score"] is None:
                continue
            target = {"score": float(pred["expected_score"])}
        yield {
            "id": "onet/" + r["question_instance_id"], "source": "evalsafe-onet", "group": r["case_id"],
            # question_mode "one": every question was its own request
            "request": "onet/" + r["question_instance_id"], "jev_model": "jev-1.13.0",
            "state": json.loads(r["state_json"]), "question": question, "target": target,
        }


def workflow(base, name):
    # the questions table keeps the original key order of criteria; the run table sorts keys
    qrows = pq.read_table(os.path.join(base, "data", "questions.parquet")).to_pylist()
    original = {(q["case_id"], q["node_id"], q["question_id"]): q for q in qrows}
    rows = pq.read_table(os.path.join(base, "data", "run_results.parquet")).to_pylist()
    for r in rows:
        if r["model"]["name"] != "jev-1.13.0":
            continue
        for q in r["questions"]:
            if q["status"] != "answered" or not q["probabilities"]:
                continue
            src = original.get((r["case_id"], q["node_id"], q["question_id"]))
            qj = json.loads(src["question_json"] if src else q["question_json"])
            state = json.loads(src["state_json"] if src else q["state_json"])
            if json.loads(q["question_json"]) != qj:  # same content, only key order may differ
                qj, state = json.loads(q["question_json"]), json.loads(q["state_json"])
            by = probs_by_option(q["probabilities"])
            kind = qj["type"]
            question = {"type": kind, "instructions": qj.get("instructions")}
            if kind == "noul":
                if qj.get("criteria"):
                    question["criteria"] = qj["criteria"]
                target = {"p_yes": by["true"]}
            elif kind == "choice":
                question["criteria"] = qj["criteria"]
                if set(by) != set(qj["criteria"]):
                    continue
                target = {"p": [by[n] for n in qj["criteria"]]}
            elif kind == "score":
                question["criteria"] = qj["criteria"]
                if set(by) != {str(i) for i in range(len(qj["criteria"]))}:
                    continue
                target = {"p": [by[str(i)] for i in range(len(qj["criteria"]))]}
            else:
                continue
            state_key = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:12]
            yield {
                "id": f"{name}/{r['case_id']}/{q['node_id']}/{q['question_id']}", "source": name,
                "group": r["case_id"], "request": f"{name}/{r['case_id']}/{state_key}",
                "jev_model": "jev-1.13.0", "state": state, "question": question, "target": target,
            }


def yuri(base):
    split_of = {"train.jsonl": "train", "validation.jsonl": "val", "test_set_30k.jsonl": "test"}
    for fname, split in split_of.items():
        path = os.path.join(base, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("source") != "yuri_v3":
                    continue
                opts, tgt = r["options"], [float(x) for x in r["target"]]
                if len(opts) != len(tgt) or not opts:
                    continue
                if r["kind"] == "noul":
                    if [o.lower() for o in opts] != ["false", "true"]:
                        continue
                    question, target = {"type": "noul", "instructions": r["question"]}, {"p_yes": tgt[1]}
                elif r["kind"] == "choice":
                    if len(set(opts)) != len(opts):
                        continue
                    question = {"type": "choice", "instructions": r["question"], "criteria": {o: None for o in opts}}
                    target = {"p": tgt}
                elif r["kind"] == "score":
                    question, target = {"type": "score", "instructions": r["question"], "criteria": list(opts)}, {"p": tgt}
                else:
                    continue
                yield {
                    "id": "yuri/" + r["id"], "source": "yuri_v3", "group": "yuri/" + r["id"],
                    "request": "yuri/" + r["id"], "jev_model": "jev-1.13", "state": r["state"],
                    "question": question, "target": target, "split": split,
                    "domain": r.get("domain"),
                }


def docs_golden(path):
    if not os.path.exists(path):
        return
    for n, line in enumerate(open(path, encoding="utf-8")):
        rec = json.loads(line)
        req, resp = rec["request"], rec["response"]
        for key, q in req["questions"].items():
            a = resp["answers"][key]
            if q["type"] == "noul":
                target = {"p_yes": a["noul"]}
            elif q["type"] == "choice":
                target = {"p": [a["probabilities"][name] for name in q["criteria"]]}
            elif q["type"] == "score":
                target = {"p": [a["probabilities"][str(i)] for i in range(len(q["criteria"]))]}
            else:
                continue
            yield {"id": f"docs/{n}/{key}", "source": "typesafe-docs", "group": f"docs/{n}", "request": f"docs/{n}",
                   "jev_model": resp["model"], "state": req["state"], "question": q, "target": target, "split": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--golden", default="data/golden/playground_pairs.jsonl")
    ap.add_argument("--out", default="data/jev_records")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = {s: open(os.path.join(args.out, s + ".jsonl"), "w", encoding="utf-8") for s in ("train", "val", "test")}
    counts = collections.Counter()

    def emit(rec):
        split = rec.pop("split", None) or bucket(rec["source"] + "|" + rec["group"])
        rec["split"] = split
        files[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[(rec["source"], split, rec["question"]["type"])] += 1

    ts = os.path.join(args.raw, "typesafeAI")
    for rec in onet(os.path.join(ts, "evalsafe-onet")):
        emit(rec)
    for name in ("evalsafe-customer-service", "evalsafe-invoice-processing", "evalsafe-security-incidents",
                 "evalsafe-agent-trace-observability"):
        for rec in workflow(os.path.join(ts, name), name):
            emit(rec)
    for rec in yuri(os.path.join(args.raw, "SargeDev", "jev-distill-corpus-v3")):
        emit(rec)
    for rec in docs_golden(args.golden):
        emit(rec)
    for f in files.values():
        f.close()

    table = collections.defaultdict(lambda: collections.Counter())
    for (source, split, kind), n in counts.items():
        table[source][f"{split}/{kind}"] = n
    print(f"{'source':38s} " + " ".join(f"{c:>11s}" for c in
          ["train/noul", "train/choice", "train/score", "val/*", "test/noul", "test/choice", "test/score"]))
    for source in sorted(table):
        t = table[source]
        val = sum(v for k, v in t.items() if k.startswith("val/"))
        print(f"{source:38s} " + " ".join(f"{v:11d}" for v in [t["train/noul"], t["train/choice"], t["train/score"], val,
                                                              t["test/noul"], t["test/choice"], t["test/score"]]))
    print("total records:", sum(counts.values()))


if __name__ == "__main__":
    main()
