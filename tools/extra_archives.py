"""Two more public archives of real Jev responses, used only for testing:

  laya-feishu-zh     128 Chinese requests x 3 runs (jev-1.13.0), from the laya repository
  open-jev-latency   11 requests x 23 runs (jev-1.13.0), from the Open-Jev repository

Both archives store a sha256 of each request, so every rebuilt request is verified
byte-for-byte before use.  Repeated runs are averaged into one target; each request's
recorded `usage` is kept for fitting the usage estimate.

The third-party files are read as data only (constants are parsed, nothing is imported).

    python -I tools/extra_archives.py <laya repo> <Open-Jev repo>
"""
import ast
import collections
import hashlib
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def mean_answer(question, answers):
    kind = question["type"]
    if kind == "noul":
        return {"p_yes": sum(a["noul"] for a in answers) / len(answers)}
    keys = list(question["criteria"]) if kind == "choice" else [str(i) for i in range(len(question["criteria"]))]
    return {"p": [sum(a["probabilities"][k] for a in answers) / len(answers) for k in keys]}


def emit(source, rid, request, responses, records, usage):
    for qid, q in request["questions"].items():
        records.append({"id": f"{source}/{rid}/{qid}", "source": source, "group": rid, "request": rid,
                        "jev_model": responses[0]["model"], "split": "test", "state": request["state"],
                        "question": {"type": q["type"], "instructions": q.get("instructions"), "criteria": q.get("criteria")},
                        "target": mean_answer(q, [r["answers"][qid] for r in responses]), "runs": len(responses)})
    usage.append({"source": source, "request": request, "response": responses[0]})


def laya(repo, records, usage):
    base = os.path.join(repo, "research/benchmarks/feishu_zh")
    consts = {}
    for node in ast.parse(open(os.path.join(base, "prompts.py"), encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper():
            consts[node.targets[0].id] = ast.literal_eval(node.value)
    V, P, C, A = (consts[k] for k in ("VIEWER", "POLICY", "CRITERIA", "ASKS"))
    by_sha = collections.defaultdict(list)
    for line in open(os.path.join(base, "results/v1/jev/raw.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok":
            by_sha[r["request_sha256"]].append(r["response"])
    n = 0
    for line in open(os.path.join(base, "data/cases.jsonl"), encoding="utf-8"):
        case = json.loads(line)
        state = {"viewer": V, "target_message_id": case["target_id"], "messages": case["messages"]}
        requests = {
            "choice": {"state": state, "questions": {"category": {"type": "choice", "instructions": P + " 按urgent、todo、valuable、noise的优先级选择一类。", "criteria": C}}},
            "four_noul": {"state": state, "questions": {k: {"type": "noul", "instructions": P + " " + q} for k, q in A.items()}},
        }
        for mode, req in requests.items():
            sha = digest(req)
            if sha in by_sha:
                emit("laya-feishu-zh", f"{case['id']}-{mode}", req, by_sha[sha], records, usage)
                n += 1
    return n, len(by_sha)


def open_jev(repo, records, usage):
    base = os.path.join(repo, "reports/inference-latency/public/jev-api-20260920")
    by_sha = collections.defaultdict(list)
    for line in open(os.path.join(base, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("success") and r.get("response", {}).get("answers"):
            by_sha[r["request_sha256"]].append(r["response"])
    n = 0
    for w in json.load(open(os.path.join(base, "requests.json"), encoding="utf-8"))["workloads"]:
        req = {"state": w["request"]["state"], "questions": w["request"]["questions"]}
        responses = by_sha.get(w["request_sha256"])
        if not responses or any(q["type"] not in ("noul", "choice", "score") for q in req["questions"].values()):
            continue
        if not all(set(r["answers"]) == set(req["questions"]) for r in responses):
            continue
        emit("open-jev-latency", w["id"], req, responses, records, usage)
        n += 1
    return n, len(by_sha)


def main():
    records, usage = [], []
    print("laya: matched %d of %d archived requests by sha256" % laya(sys.argv[1], records, usage))
    print("open-jev: matched %d of %d archived requests" % open_jev(sys.argv[2], records, usage))
    with open(os.path.join(OUT, "jev_records/extra_test.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "golden/archive_usage.jsonl"), "w", encoding="utf-8") as f:
        for r in usage:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("records", len(records), collections.Counter((r["source"], r["question"]["type"]) for r in records), "usage rows", len(usage))


if __name__ == "__main__":
    main()
