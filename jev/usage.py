"""`usage` accounting.

Jev's tokenizer is not public, so `input_tokens` / `output_tokens` cannot be computed
exactly.  They are estimated with linear formulas fitted to usage numbers recorded next to
real requests (python -m jev.usage refits and prints the table):

  jev-1.14.0   13 example requests in TypeSafe's docs (data/golden/playground_pairs.jsonl)
  jev-1.13.0   139 archived requests (data/golden/archive_usage.jsonl, tools/extra_archives.py)

  output_tokens  tracks the size of the answers themselves: tokens of the compact answers
                 JSON without a Score's legend/probabilities, plus a small per-type term.
  input_tokens   a fixed preamble, the state once, each question's text, and a
                 per-question / per-option overhead.

Fit error with the cl100k counter: input 0.5-1% (1.13) and 3% (1.14) on average; output
about 1-7 tokens.  This is an estimate, not Jev's accounting.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable

Count = Callable[[str], int]

# coefficients per token counter and Jev version:
#   OUT = (answer_tokens, per_noul, per_score)   IN = (base, state_tokens, question_tokens, per_question, per_option)
FIT = {
    "cl100k": {
        "jev-1.13.0": {"OUT": (1.15, 0.6, -15.61), "IN": (274.73, 1.0, 1.04, 6.19, 11.64)},
        "jev-1.14.0": {"OUT": (0.97, 4.5, -2.89), "IN": (240.48, 1.16, 1.38, 13.7, 6.25)},
    },
    "qwen": {   # fallback when tiktoken's cl100k table is not available
        "jev-1.13.0": {"OUT": (1.06, 1.01, -15.83), "IN": (451.64, 0.78, 0.95, 54.19, 5.95)},
        "jev-1.14.0": {"OUT": (0.92, 4.0, -2.62), "IN": (244.46, 1.02, 1.38, 13.2, 6.27)},
    },
}

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cl100k: Count | None | bool = None


def cl100k() -> Count | None:
    """tiktoken's cl100k counter from the local cache (models/tiktoken), or None.  Never downloads."""
    global _cl100k
    if _cl100k is None:
        cache = os.environ.get("TIKTOKEN_CACHE_DIR") or os.path.join(_ROOT, "models", "tiktoken")
        try:
            if not os.path.isdir(cache) or not os.listdir(cache):
                raise FileNotFoundError(cache)
            os.environ["TIKTOKEN_CACHE_DIR"] = cache
            import tiktoken

            enc = tiktoken.get_encoding("cl100k_base")
            _cl100k = lambda s: len(enc.encode(s, disallowed_special=()))
        except Exception:
            _cl100k = False
    return _cl100k or None


def _text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def answer_tokens(answers: dict, count: Count) -> int:
    slim = {}
    for k, a in answers.items():
        a = dict(a)
        if a.get("type") == "score":
            a.pop("legend", None)
            a.pop("probabilities", None)
        slim[k] = a
    return count(json.dumps(slim, ensure_ascii=False, separators=(",", ":")))


def question_features(questions: dict, count: Count) -> tuple[int, int]:
    """-> (tokens of the question text, number of options/levels)"""
    tokens = options = 0
    for q in questions.values():
        if q.get("instructions") is not None:
            tokens += count(_text(q["instructions"]))
        c = q.get("criteria")
        if isinstance(c, dict):
            tokens += sum(count(str(k)) + (count(_text(v)) if v is not None else 0) for k, v in c.items())
            options += len(c)
        elif isinstance(c, list):
            tokens += sum(count(_text(v)) for v in c)
            options += len(c)
    return tokens, options


def features(state: Any, questions: dict, answers: dict, count: Count):
    kinds = [a.get("type") for a in answers.values()]
    qtok, nopt = question_features(questions, count)
    return ([answer_tokens(answers, count), kinds.count("noul"), kinds.count("score")],
            [1, count(_text(state)), qtok, len(questions), nopt])


def estimate(model: str, state: Any, questions: dict, answers: dict, fallback: Count) -> dict:
    """model: the versioned ID answering.  fallback: the engine's own token counter."""
    count, table = (cl100k(), FIT["cl100k"]) if cl100k() else (fallback, FIT["qwen"])
    coef = table.get(model) or table["jev-1.14.0"]
    xo, xi = features(state, questions, answers, count)
    dot = lambda w, x: sum(a * b for a, b in zip(w, x))
    return {"input_tokens": max(1, round(dot(coef["IN"], xi))), "output_tokens": max(1, round(dot(coef["OUT"], xo)))}


def fit(base: str = "models/Qwen3.5-0.8B-Base"):
    import numpy as np

    from .vendor.kev.model import load_tokenizer

    tok = load_tokenizer(base)
    counters = {"qwen": lambda s: len(tok(s, add_special_tokens=False).input_ids)}
    if cl100k():
        counters["cl100k"] = cl100k()
    rows = []
    for path in ("data/golden/playground_pairs.jsonl", "data/golden/archive_usage.jsonl"):
        for line in open(os.path.join(_ROOT, path), encoding="utf-8"):
            r = json.loads(line)
            if r["response"].get("usage"):
                rows.append(r)
    for name, count in counters.items():
        for version in ("jev-1.13.0", "jev-1.14.0"):
            sub = [r for r in rows if r["response"]["model"] == version]
            feats = [features(r["request"]["state"], r["request"]["questions"], r["response"]["answers"], count) for r in sub]
            for kind, x, y in (("OUT", [f[0] for f in feats], [r["response"]["usage"]["output_tokens"] for r in sub]),
                               ("IN", [f[1] for f in feats], [r["response"]["usage"]["input_tokens"] for r in sub])):
                x, y = np.array(x, float), np.array(y, float)
                w, *_ = np.linalg.lstsq(x, y, rcond=None)
                err = x @ w - y
                print(f"{name:7s} {version} {kind:3s} {tuple(np.round(w, 2).tolist())} | n={len(y)} mean abs error "
                      f"{np.abs(err).mean():.1f} tokens ({100 * np.abs(err / y).mean():.1f}%), worst {np.abs(err).max():.0f}")


if __name__ == "__main__":
    fit()
