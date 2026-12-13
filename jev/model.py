"""The decision model behind our Jev reproduction.

What is publicly known about Jev's design is small: it is transformer-based, it is not
autoregressive, it reads the `state` once and answers every question against it in
parallel, questions never see each other, Score levels are each judged on their own, and
a Choice sees its options together (their order can matter).  This module implements a
model with exactly those properties:

    state ──► causal backbone (run once, cached)
                 ├─ noul branch      <q> instructions <opt>no</opt><opt>yes</opt> <decide>
                 ├─ choice branch    <q> instructions <opt>a</opt><opt>b</opt>...  <decide>
                 └─ score: one branch PER LEVEL, each a yes/no on that level alone

A pointer head reads each branch at <decide>.  Nothing is generated.

The backbone wrapper, block-causal encoding and pointer head are vendored from kev
(Apache-2.0, jev/vendor/kev).  The request rendering, the independent-level Score readout,
the per-type calibration scales and the distillation loss are ours.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vendor.kev import model as kev

JSON = Any
TYPES = ("noul", "choice", "score")


# --------------------------------------------------------------------------- rendering
def render(v: JSON, indent: int = 0) -> str:
    """Flatten str | object | array into the text the model reads; field names stay as labels.
    (Same layout the kev checkpoints were trained on.)"""
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (str, int, float)):
        return str(v)
    if isinstance(v, list):
        return "\n".join(f"{pad}- {x if isinstance(x, str) else render(x, indent + 1).lstrip()}" for x in v)
    return "\n".join(
        f"{pad}{k}:\n{render(x, indent + 1)}" if isinstance(x, (dict, list)) else f"{pad}{k}: {render(x)}"
        for k, x in v.items())


def option_text(name: str, desc: JSON) -> str:
    return name if desc is None or desc == "" else f"{name}: {render(desc)}"


@dataclass
class Plan:
    """How one wire question maps onto model branches."""
    kind: str
    branches: list[dict]          # each {"instr": str, "options": [str, ...]}
    n: int                        # number of options / levels reported


def plan(question: dict) -> Plan:
    kind = question["type"]
    instr = render(question.get("instructions"))
    crit = question.get("criteria")
    if kind == "noul":
        crit = crit or {}
        return Plan("noul", [{"instr": instr, "options": [option_text("no", crit.get("false")),
                                                          option_text("yes", crit.get("true"))]}], 2)
    if kind == "choice":
        return Plan("choice", [{"instr": instr, "options": [option_text(k, v) for k, v in crit.items()]}], len(crit))
    if kind == "score":
        # Jev judges every level on its own: the model never sees a level's index or its neighbours.
        return Plan("score", [{"instr": instr, "options": ["no", option_text("yes", level)]} for level in crit], len(crit))
    raise ValueError(f"unsupported question type {kind!r}")


# --------------------------------------------------------------------------- model
class JevModel(nn.Module):
    """Backbone + pointer head + one learned logit scale per question type."""

    def __init__(self, decision: kev.DecisionModel, tok, max_state: int = 8192, max_branch_extra: int = 2048):
        super().__init__()
        self.net = decision
        self.tok = tok
        self.net.head.temperature = 1.0      # calibration lives in log_scale, trained against Jev
        self.log_scale = nn.Parameter(torch.zeros(len(TYPES)))
        self.max_state, self.max_branch = max_state, max_state + max_branch_extra

    # ---- loading / saving
    @classmethod
    def load(cls, base: str, checkpoint: str | None, device: str = "cuda", dtype=torch.bfloat16, lora: int = 16,
             trainable: bool = False, **kw) -> "JevModel":
        """base: backbone directory or hub id.  checkpoint: a directory holding a LoRA adapter
        (adapter_model.safetensors), head.pt and optionally jev_head.json (our scales)."""
        from safetensors.torch import load_file

        tok = kev.load_tokenizer(base)
        net = kev.DecisionModel(base, tok, device, lora=lora, dtype=dtype)
        scales = None
        if checkpoint:
            adapter = load_file(os.path.join(checkpoint, "adapter_model.safetensors"))
            own = net.lm.state_dict()
            # peft saves "…lora_A.weight"; a live PeftModel names it "…lora_A.default.weight"
            mapped = {}
            for k, v in adapter.items():
                k2 = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
                k2 = k2 if k2 in own else "base_model.model." + k2
                mapped[k2] = v
            missing = [k for k in mapped if k not in own]
            if missing:
                raise RuntimeError(f"adapter keys not found in backbone: {missing[:3]} (+{len(missing) - 3})")
            expected = [k for k in own if "lora_" in k]
            if set(expected) - set(mapped):
                raise RuntimeError(f"adapter is missing {len(set(expected) - set(mapped))} LoRA tensors")
            net.lm.load_state_dict({k: v.to(own[k].dtype) for k, v in mapped.items()}, strict=False)
            # head.pt is a pickle written by a third party: tensors and plain containers only
            meta = torch.load(os.path.join(checkpoint, "head.pt"), map_location="cpu", weights_only=True)
            net.head.load_state_dict(meta["head"])
            sidecar = os.path.join(checkpoint, "jev_head.json")
            if os.path.exists(sidecar):
                scales = json.load(open(sidecar))["log_scale"]
        m = cls(net, tok, **kw)
        if scales is not None:
            with torch.no_grad():
                m.log_scale.copy_(torch.tensor(scales))
        m.to(device)
        for p in m.net.lm.parameters():
            p.requires_grad_(False)
        if trainable:
            for n, p in m.net.lm.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(True)
        m.train(trainable)
        return m

    def save(self, out_dir: str, extra: dict | None = None):
        from safetensors.torch import save_file

        os.makedirs(out_dir, exist_ok=True)
        lora = {k.replace(".default.weight", ".weight"): v.detach().float().cpu().contiguous()
                for k, v in self.net.lm.state_dict().items() if "lora_" in k}
        save_file(lora, os.path.join(out_dir, "adapter_model.safetensors"))
        torch.save({"head": {k: v.detach().float().cpu() for k, v in self.net.head.state_dict().items()}},
                   os.path.join(out_dir, "head.pt"))
        json.dump({"log_scale": self.log_scale.detach().float().cpu().tolist(), "types": list(TYPES), **(extra or {})},
                  open(os.path.join(out_dir, "jev_head.json"), "w"), indent=1)

    # ---- encoding
    def encode(self, state: JSON, plans: Sequence[Plan]) -> dict:
        rec = {"state": render(state),
               "questions": [{"instr": b["instr"], "options": b["options"], "label": 0} for p in plans for b in p.branches]}
        return kev.encode(self.tok, rec, max_state=self.max_state, max_branch=self.max_branch, strict=True)

    # ---- readout: branch logits -> per-question logits over its options
    def _question_logits(self, plans: Sequence[Plan], branch_logits: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        out, i = [], 0
        scale = self.log_scale.exp()
        for p in plans:
            t = TYPES.index(p.kind)
            if p.kind == "score":
                zs = torch.stack([z[1] - z[0] for z in branch_logits[i:i + p.n]])   # one yes-vs-no margin per level
                out.append(zs * scale[t])
                i += p.n
            else:
                out.append(branch_logits[i] * scale[t])
                i += 1
        return out

    def forward_requests(self, requests: Sequence[tuple[JSON, Sequence[Plan]]]) -> list[list[torch.Tensor]]:
        """Training forward: every state runs once and its branches continue from it."""
        encs = [self.encode(state, plans) for state, plans in requests]
        logits = self.net.forward_batch(encs, shared_prefix=True)
        return [self._question_logits(plans, zs) for (_, plans), zs in zip(requests, logits)]

    STATE_CHUNK = 4096

    @torch.no_grad()
    def _read_state(self, enc: dict):
        """Run the state tokens through the backbone and return its cache.  Long states are read in
        chunks that continue from the cache, so peak memory does not grow with the pass length."""
        from transformers import DynamicCache

        dev, n = self.net.device, enc["seg"].count(0)
        cache = DynamicCache(config=self.net.lm.config)
        for a in range(0, n, self.STATE_CHUNK):
            b = min(n, a + self.STATE_CHUNK)
            extra = {"attention_mask": torch.ones((1, b), dtype=torch.long, device=dev)} if a else {}
            cache = self.net.lm(input_ids=torch.tensor([enc["ids"][a:b]], device=dev), position_ids=torch.tensor([enc["pos"][a:b]], device=dev),
                                past_key_values=cache, use_cache=True, **extra).past_key_values
        return cache

    @torch.no_grad()
    def answer(self, state: JSON, questions: dict[str, dict]) -> dict[str, dict]:
        """Raw answers for one request: {"p_yes"} for noul, {"probs": [...]} for choice/score."""
        ids = list(questions)
        plans = [plan(questions[q]) for q in ids]
        enc = self.encode(state, plans)
        S, _, rows = kev.rows_of(enc)
        cache = self._read_state(enc)                            # the state, once
        hs = self.net._rows_hidden([(r["ids"], r["pos"]) for r in rows], cache=cache, prefix_len=len(S))
        dev = self.net.device
        branch_logits = [self.net.head(h[r["decide"]], h[torch.tensor(r["opts"], device=dev)]) for h, r in zip(hs, rows)]
        out = {}
        for qid, p, z in zip(ids, plans, self._question_logits(plans, branch_logits)):
            probs = F.softmax(z.float(), -1).cpu().tolist()
            out[qid] = {"p_yes": probs[1]} if p.kind == "noul" else {"probs": probs}
        out["_tokens"] = {"state": len(S), "branches": sum(len(r["ids"]) for r in rows)}
        return out


# --------------------------------------------------------------------------- loss
def distill_loss(kind: str, logits: torch.Tensor, target: dict) -> torch.Tensor:
    """Match Jev's recorded answer.

    Full distributions (and P(yes)) are matched with soft-target cross-entropy, whose minimum
    is Jev's distribution itself.  Where only the expected level was published (EvalSafe
    O*NET scores) we match the expectation instead."""
    logits = logits.float()
    if kind == "noul":
        t = torch.tensor([1.0 - target["p_yes"], target["p_yes"]], device=logits.device)
        return -(t * F.log_softmax(logits, -1)).sum()
    if "p" in target:
        t = torch.tensor(target["p"], device=logits.device, dtype=torch.float32)
        t = t / t.sum().clamp_min(1e-9)
        return -(t * F.log_softmax(logits, -1)).sum()
    n = logits.shape[-1]
    levels = torch.arange(n, device=logits.device, dtype=torch.float32)
    mean = (F.softmax(logits, -1) * levels).sum()
    return ((mean - target["score"]) / max(1, n - 1)) ** 2 * 4.0
