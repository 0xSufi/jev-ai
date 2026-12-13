"""Distill recorded Jev answers into the decision model.

    python -m jev.train --out runs/d1 --steps 3000

Each step is either one long EvalSafe state with a sample of its questions (the state runs
once; the questions branch from it) or a pack of short corpus scenarios.  The loss matches
Jev's recorded probabilities (jev.model.distill_loss).  Only the LoRA adapter, the pointer
head and three logit scales are trained.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time

import torch

from .metrics import Tally
from .model import JevModel, distill_loss, plan, render


def est_tokens(text: str) -> int:
    return len(text) // 4 + 2


def question_cost(q: dict) -> int:
    """Rough branch tokens a question adds (a score costs one branch per level)."""
    instr = est_tokens(render(q.get("instructions")))
    crit = q.get("criteria")
    if q["type"] == "score":
        return sum(instr + est_tokens(render(c)) + 8 for c in crit)
    if q["type"] == "choice":
        return instr + sum(est_tokens(str(k)) + est_tokens(render(v)) + 3 for k, v in crit.items())
    return instr + sum(est_tokens(render(v)) for v in (crit or {}).values()) + 10


class Data:
    def __init__(self, path, tok, max_state_tokens, yuri_limit, seed, source_weight=None):
        rng = random.Random(seed)
        groups = collections.defaultdict(list)      # long official states: (source, state) -> records
        self.short = []                             # corpus scenarios, one question each
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["source"] == "yuri_v3":
                self.short.append(r)
            else:
                key = (r["source"], json.dumps(r["state"], sort_keys=True, ensure_ascii=False))
                groups[key].append(r)
        if yuri_limit and len(self.short) > yuri_limit:
            self.short = rng.sample(self.short, yuri_limit)
        self.groups, dropped = [], 0
        for (source, _), recs in groups.items():
            n = len(tok(render(recs[0]["state"]), add_special_tokens=False).input_ids)
            if n > max_state_tokens:
                dropped += len(recs)
                continue
            self.groups.append({"source": source, "state": recs[0]["state"], "state_tokens": n, "recs": recs})
        self.weights = [len(g["recs"]) * (source_weight or {}).get(g["source"], 1.0) for g in self.groups]
        self.by_source = collections.defaultdict(list)
        for g in self.groups:
            self.by_source[g["source"]].append(g)
        self.dropped = dropped

    def describe(self):
        by = collections.Counter()
        for g in self.groups:
            by[g["source"]] += len(g["recs"])
        return {"long_states": len(self.groups), "long_questions": dict(by), "dropped_over_context": self.dropped,
                "short_scenarios": len(self.short)}

    def batch(self, rng, p_long, budget, long_room=700):
        """-> list of (state, [record, ...]) fitting roughly `budget` tokens.  A long state is read once per
        step, so it is given at least `long_room` tokens of questions to make that read count."""
        if self.groups and rng.random() < p_long:
            first = rng.choices(self.groups, weights=self.weights, k=1)[0]
            peers = self.by_source[first["source"]]
            out, widest, q_used = [], 0, 0
            for g in [first] + [peers[rng.randrange(len(peers))] for _ in range(11)]:
                # states of one step are padded to the widest, so count them at that width
                wide = max(widest, g["state_tokens"])
                if out and (g["state_tokens"] * 2 < widest or (len(out) + 1) * wide + q_used + 300 > budget):
                    continue
                if not out:   # the longer the state, the less room memory leaves for questions
                    room = max(long_room if wide <= 4000 else long_room * 6 // 10 if wide <= 8000 else long_room * 4 // 10, budget - wide)
                else:
                    room = budget - (len(out) + 1) * wide - q_used
                recs, used = [], 0
                for r in rng.sample(g["recs"], len(g["recs"])):
                    c = question_cost(r["question"])
                    if recs and used + c > room:
                        continue
                    recs.append(r)
                    used += c
                    if used >= room:
                        break
                out.append((g["state"], recs))
                widest, q_used = wide, q_used + used
            return out
        out, used = [], 0
        while used < budget:
            r = self.short[rng.randrange(len(self.short))]
            used += est_tokens(render(r["state"])) + question_cost(r["question"])
            out.append((r["state"], [r]))
        return out


@torch.no_grad()
def validate(model, requests):
    was = model.training
    model.eval()
    tallies = collections.defaultdict(Tally)
    for recs in requests:
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = model.answer(recs[0]["state"], {str(i): r["question"] for i, r in enumerate(recs)})
        except ValueError:
            continue
        for i, r in enumerate(recs):
            kind = r["question"]["type"]
            a = raw[str(i)]
            cand = {"p_yes": a["p_yes"]} if kind == "noul" else {"p": a["probs"]}
            group = "official" if r["source"].startswith("evalsafe") else "corpus"
            tallies[group].add(kind, r["target"], cand, len(r["question"]["criteria"]) if kind != "noul" else 2)
    model.train(was)
    return {k: t.summary() for k, t in tallies.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/Qwen3.5-0.8B-Base")
    ap.add_argument("--init", default="models/kev-0.8b")
    ap.add_argument("--train", default="data/jev_records/train.jsonl")
    ap.add_argument("--val", default="data/jev_records/val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--budget", type=int, default=3500, help="approximate tokens per step")
    ap.add_argument("--p-long", type=float, default=0.6, help="share of steps on long official states")
    ap.add_argument("--long-room", type=int, default=2500, help="question tokens per long-state step, at least")
    ap.add_argument("--source-weight", default="", help="sampling multipliers, e.g. evalsafe-onet=2.5,evalsafe-customer-service=0.5")
    ap.add_argument("--max-state", type=int, default=12000)
    ap.add_argument("--gpu-fraction", type=float, default=0.38, help="hard cap on this process's share of GPU memory")
    ap.add_argument("--yuri-limit", type=int, default=200000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=2e-4)
    ap.add_argument("--scale-lr", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-limit", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this much wall-clock time (0 = no limit)")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)   # the GPU is shared: never crowd out other jobs
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train.log"), "a")

    def say(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    model = JevModel.load(args.base, args.init, device="cuda", dtype=torch.bfloat16, trainable=True, max_state=16384)
    model.net.lm.get_base_model().gradient_checkpointing = True   # recompute layers on backward: ~5x less memory
    for p in model.net.head.parameters():
        p.requires_grad_(True)
    lora = [p for n, p in model.net.lm.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": lora, "lr": args.lr, "weight_decay": 0.01},
        {"params": list(model.net.head.parameters()), "lr": args.head_lr, "weight_decay": 0.0},
        {"params": [model.log_scale], "lr": args.scale_lr, "weight_decay": 0.0},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]

    def set_lr(step):
        f = (step + 1) / args.warmup if step < args.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f

    weights = {k: float(v) for k, v in (kv.split("=") for kv in args.source_weight.split(",") if kv)}
    data = Data(args.train, model.tok, args.max_state, args.yuri_limit, args.seed, weights)
    say(f"data: {json.dumps(data.describe())}")
    say(f"trainable: lora {sum(p.numel() for p in lora) / 1e6:.1f}M, head {sum(p.numel() for p in model.net.head.parameters()) / 1e6:.2f}M | args {vars(args)}")

    # a fixed validation sample: whole requests, half official and half corpus
    from tools.evaluate import load_requests
    val_requests = load_requests(args.val, args.val_limit, seed=1)

    best, t0, ema, oom = -1.0, time.time(), None, 0
    for step in range(args.steps):
        set_lr(step)
        batch = data.batch(rng, args.p_long, args.budget, args.long_room)
        try:
            requests = [(state, [plan(r["question"]) for r in recs]) for state, recs in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.forward_requests(requests)
            losses = [distill_loss(r["question"]["type"], z, r["target"])
                      for (_, recs), zs in zip(batch, logits) for r, z in zip(recs, zs)]
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora + list(model.net.head.parameters()), 1.0)
            opt.step()
        except (torch.OutOfMemoryError, ValueError) as e:
            oom += 1
            opt.zero_grad(set_to_none=True)
            del batch
            torch.cuda.empty_cache()
            if oom <= 5 or oom % 50 == 0:
                say(f"step {step}: skipped a batch ({type(e).__name__}: {str(e)[:90]})")
            losses = None
        if losses is not None:
            v = float(loss.detach())
            ema = v if ema is None else 0.98 * ema + 0.02 * v
        if losses is not None and step % 25 == 0:
            say(f"step {step:5d} loss {v:.4f} ema {ema:.4f} q={len(losses):3d} lr {opt.param_groups[0]['lr']:.2e} "
                f"scale {[round(x, 2) for x in model.log_scale.exp().tolist()]} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G "
                f"{(time.time() - t0) / (step + 1):.2f}s/step skipped {oom}")
        out_of_time = args.minutes and (time.time() - t0) > args.minutes * 60
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps or out_of_time:
            s = validate(model, val_requests)
            score = s.get("official", {}).get("overall", 0.0)
            say(f"VAL step {step + 1}: official {score:.4f} corpus {s.get('corpus', {}).get('overall', 0):.4f} | {json.dumps(s)}")
            model.save(os.path.join(args.out, "last"), {"step": step + 1, "val": s})
            if score > best:
                best = score
                model.save(os.path.join(args.out, "best"), {"step": step + 1, "val": s})
                say(f"saved best ({best:.4f})")
        if out_of_time:
            say("time budget reached")
            break
    say(f"done. best official val agreement {best:.4f}; skipped batches {oom}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
