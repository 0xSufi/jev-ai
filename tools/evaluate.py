"""Measure how closely a checkpoint reproduces Jev's recorded answers on held-out requests.

Requests are replayed as they were sent (all of a request's questions against one state),
then scored with TypeSafe's EvalSafe metrics (jev/metrics.py).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jev.metrics import Tally  # noqa: E402
from jev.model import JevModel  # noqa: E402


def load_requests(path, limit_per_source, seed=0, sources=None):
    by_req = collections.OrderedDict()
    for one in path.split(","):
        for line in open(one, encoding="utf-8"):
            r = json.loads(line)
            if sources and r["source"] not in sources:
                continue
            by_req.setdefault((r["source"], r["request"]), []).append(r)
    per_source = collections.defaultdict(list)
    for (source, _), recs in by_req.items():
        per_source[source].append(recs)
    rng = random.Random(seed)
    out = []
    for source, reqs in per_source.items():
        rng.shuffle(reqs)
        n = 0
        for recs in reqs:
            if limit_per_source and n >= limit_per_source:
                break
            out.append(recs)
            n += len(recs)
    return out


@torch.no_grad()
def run(model, requests, log_every=200):
    tallies = collections.defaultdict(Tally)
    skipped, t0, done = collections.Counter(), time.time(), 0
    for recs in requests:
        questions = {str(i): r["question"] for i, r in enumerate(recs)}
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = model.answer(recs[0]["state"], questions)
        except ValueError as e:      # over the context limit
            skipped[recs[0]["source"]] += len(recs)
            continue
        for i, r in enumerate(recs):
            kind = r["question"]["type"]
            a = raw[str(i)]
            cand = {"p_yes": a["p_yes"]} if kind == "noul" else {"p": a["probs"]}
            n = len(r["question"]["criteria"]) if kind != "noul" else 2
            tallies[r["source"]].add(kind, r["target"], cand, n)
            if r["source"].startswith("evalsafe"):
                tallies["EVALSAFE (all five)"].add(kind, r["target"], cand, n)
        done += len(recs)
        if log_every and done // log_every != (done - len(recs)) // log_every:
            print(f"  {done} answers, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return {k: t.summary() for k, t in tallies.items()}, dict(skipped), time.time() - t0


def show(summary, title):
    print(title)
    print(f"{'source':38s} {'overall':>8s} | {'noul':>6s} {'|dP|':>6s} {'same':>6s} | {'choice':>6s} {'TV':>6s} {'same':>6s} | {'score':>6s} {'|dS|':>6s} {'n':>6s}")
    for src in sorted(summary):
        s = summary[src]
        f = lambda k, x: (f"{s[k][x]:6.3f}" if k in s and s[k][x] is not None else "     -")
        n = sum(v["n"] for k, v in s.items() if k != "overall")
        print(f"{src:38s} {s['overall']:8.4f} | {f('noul','agreement')} {f('noul','mean_abs_diff')} {f('noul','same_pick')} | "
              f"{f('choice','agreement')} {f('choice','mean_abs_diff')} {f('choice','same_pick')} | {f('score','agreement')} {f('score','mean_abs_diff')} {n:6d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/Qwen3.5-0.8B-Base")
    ap.add_argument("--checkpoint", default="checkpoints/jev-repro-0.8b")
    ap.add_argument("--data", default="data/jev_records/test.jsonl,data/jev_records/extra_test.jsonl", help="comma-separated record files")
    ap.add_argument("--limit-per-source", type=int, default=0)
    ap.add_argument("--sources", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--gpu-fraction", type=float, default=0.38)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    model = JevModel.load(args.base, args.checkpoint, device="cuda", dtype=torch.bfloat16, max_state=16384)
    reqs = load_requests(args.data, args.limit_per_source, sources=set(args.sources.split(",")) if args.sources else None)
    summary, skipped, secs = run(model, reqs)
    show(summary, f"Agreement with recorded Jev answers — {args.name or args.checkpoint} ({sum(len(r) for r in reqs)} answers, {secs:.0f}s)")
    if skipped:
        print("skipped (over context):", skipped)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"checkpoint": args.checkpoint, "data": args.data, "summary": summary, "skipped": skipped}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
