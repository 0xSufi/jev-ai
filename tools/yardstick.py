"""How close is every other model to Jev on the held-out EvalSafe cases?

Uses the same case split as tools/build_dataset.py, so these numbers are directly
comparable with our model's test-set agreement with Jev.
"""
from __future__ import annotations

import collections
import json
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jev.metrics import Tally  # noqa: E402
from tools.build_dataset import bucket, probs_by_option  # noqa: E402

RAW = "data/raw/typesafeAI"


def to_target(kind, plist, expected, order):
    if kind == "score" and not plist:
        return {"score": float(expected)} if expected is not None else None
    if not plist:
        return None
    by = probs_by_option(plist)
    if kind == "noul":
        return {"p_yes": by["true"]} if "true" in by else None
    if set(by) != set(order):
        return None
    return {"p": [by[o] for o in order]}


def main(split="test"):
    tallies = collections.defaultdict(Tally)
    by_source = collections.defaultdict(lambda: collections.defaultdict(Tally))
    missing = collections.Counter()
    # ---- O*NET: one row per (model, question)
    rows = pq.read_table(f"{RAW}/evalsafe-onet/data/run_results.parquet").to_pylist()
    by_q = collections.defaultdict(dict)
    for r in rows:
        if bucket("evalsafe-onet|" + r["case_id"]) != split:
            continue
        q = json.loads(r["question_json"])
        order = [c["name"] for c in q["choices"]] if r["kind"] == "choice" else [str(l["value"]) for l in q.get("levels", [])]
        n = len(order)
        pred = r["prediction"]
        by_q[("evalsafe-onet", r["question_instance_id"])][r["model"]["name"].split("/")[-1]] = (r["kind"], n, to_target(r["kind"], pred["probabilities"], pred["expected_score"], order) if r["status"] == "ok" else None)
        cons = r["consensus"]
        by_q[("evalsafe-onet", r["question_instance_id"])]["consensus (Astra+Fable)"] = (r["kind"], n, to_target(r["kind"], cons["probabilities"], cons["expected_score"], order))
    # ---- workflows: questions nested per (model, case)
    for name in ("evalsafe-customer-service", "evalsafe-invoice-processing", "evalsafe-security-incidents",
                 "evalsafe-agent-trace-observability"):
        qrows = pq.read_table(f"{RAW}/{name}/data/questions.parquet").to_pylist()
        cons = {(q["case_id"], q["node_id"], q["question_id"]): q["consensus"] for q in qrows}
        for r in pq.read_table(f"{RAW}/{name}/data/run_results.parquet").to_pylist():
            if bucket(name + "|" + r["case_id"]) != split:
                continue
            model = r["model"]["name"].split("/")[-1]
            for q in r["questions"]:
                qj = json.loads(q["question_json"])
                kind = qj["type"]
                order = list(qj["criteria"]) if kind == "choice" else [str(i) for i in range(len(qj["criteria"]))] if kind == "score" else ["false", "true"]
                key = (name, r["case_id"], q["node_id"], q["question_id"])
                by_q[key][model] = (kind, len(order), to_target(kind, q["probabilities"], q["expected_score"], order) if q["status"] == "answered" else None)
                c = cons.get(key[1:])
                if c:
                    by_q[key]["consensus (Astra+Fable)"] = (kind, len(order), to_target(kind, c["probabilities"], c["expected_score"], order))
    for key, per_model in by_q.items():
        ref = per_model.get("jev-1.13.0")
        if not ref or ref[2] is None:
            continue
        kind, n, ref_t = ref
        for model, (_, _, t) in per_model.items():
            if model == "jev-1.13.0":
                continue
            model = model.lower() if model.lower().startswith("deepseek") else model
            if t is None:
                missing[model] += 1
                continue
            if kind == "score" and "p" in ref_t and "p" not in t:
                continue
            tallies[model].add(kind, ref_t, t, n)
            by_source[key[0]][model].add(kind, ref_t, t, n)
    out = {m: t.summary() for m, t in tallies.items()}
    print(f"Agreement with jev-1.13.0 on held-out EvalSafe cases (split={split}); 1.0 = identical answers")
    print(f"{'model':28s} {'overall':>8s} | {'noul':>6s} {'|dP|':>6s} {'same':>6s} | {'choice':>6s} {'TV':>6s} {'same':>6s} | {'score':>6s} {'n':>6s} {'failed':>6s}")
    for m, s in sorted(out.items(), key=lambda kv: -kv[1].get("overall", 0)):
        f = lambda k, x: (f"{s[k][x]:6.3f}" if k in s and s[k][x] is not None else "     -")
        n = sum(v["n"] for k, v in s.items() if k != "overall")
        print(f"{m:28s} {s['overall']:8.4f} | {f('noul','agreement')} {f('noul','mean_abs_diff')} {f('noul','same_pick')} | "
              f"{f('choice','agreement')} {f('choice','mean_abs_diff')} {f('choice','same_pick')} | {f('score','agreement')} {n:6d} {missing[m]:6d}")
    print("\nper dataset (overall | noul / choice / score agreement):")
    per = {}
    for source in sorted(by_source):
        per[source] = {m: t.summary() for m, t in by_source[source].items()}
        best = sorted(per[source].items(), key=lambda kv: -kv[1].get("overall", 0))[:3]
        g = lambda s, k: f"{s[k]['agreement']:.3f}" if k in s else "  -  "
        print(f"  {source:36s} " + "   ".join(f"{m} {s['overall']:.4f} ({g(s, 'noul')}/{g(s, 'choice')}/{g(s, 'score')})" for m, s in best))
    os.makedirs("results", exist_ok=True)
    json.dump({"all": out, "per_dataset": per}, open(f"results/yardstick_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
