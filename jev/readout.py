"""Turn raw per-option probabilities into Jev answers.

Every rule here is taken from TypeSafe's public documentation and checked against the
recorded jev-1.14.0 answers in data/golden:

* Choice confidence  = (p_max - 1/n) / (1 - 1/n)
* Score confidence   = max(0, 1 - sum_i p_i*|i - m| / MAD_unif),  m = argmax level
* Score              = sum_i i * p_i   (computed before rounding)
* All numbers are reported to two decimals; probabilities still sum to 1.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

DECIMALS = 2


def _round(x: float) -> float:
    # round-half-up on the decimal representation, never returning -0.0
    q = 10 ** DECIMALS
    return math.floor(x * q + 0.5 + 1e-9) / q + 0.0


def normalize(probs: Sequence[float]) -> list[float]:
    total = float(sum(probs))
    if not probs:
        raise ValueError("empty distribution")
    if not math.isfinite(total) or total <= 0:
        return [1.0 / len(probs)] * len(probs)
    return [max(0.0, float(p)) / total for p in probs]


def round_distribution(probs: Sequence[float]) -> list[float]:
    """Round to DECIMALS places with the largest-remainder method so the result sums to 1."""
    q = 10 ** DECIMALS
    scaled = [p * q for p in probs]
    floors = [math.floor(s + 1e-9) for s in scaled]
    missing = q - sum(floors)
    order = sorted(range(len(probs)), key=lambda i: (-(scaled[i] - floors[i]), i))
    for i in order[:max(0, missing)]:
        floors[i] += 1
    return [f / q for f in floors]


def choice_confidence(probs: Sequence[float]) -> float:
    n = len(probs)
    if n <= 1:
        return 1.0
    return (max(probs) - 1.0 / n) / (1.0 - 1.0 / n)


def score_confidence(probs: Sequence[float]) -> float:
    n = len(probs)
    if n <= 1:
        return 1.0
    m = max(range(n), key=lambda i: (probs[i], -i))  # first index of the maximum
    spread = sum(p * abs(i - m) for i, p in enumerate(probs))
    even_spread = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return max(0.0, 1.0 - spread / even_spread)


def noul_answer(p_yes: float) -> dict[str, Any]:
    p = min(1.0, max(0.0, float(p_yes)))
    return {"type": "noul", "noul": _round(p)}


def choice_answer(names: Sequence[str], probs: Sequence[float]) -> dict[str, Any]:
    p = normalize(probs)
    best = max(range(len(p)), key=lambda i: (p[i], -i))  # ties go to the earlier option
    rounded = round_distribution(p)
    return {
        "type": "choice",
        "choice": names[best],
        "confidence": _round(choice_confidence(p)),
        "probabilities": {name: r for name, r in zip(names, rounded)},
    }


def score_answer(levels: Sequence[Any], probs: Sequence[float]) -> dict[str, Any]:
    p = normalize(probs)
    rounded = round_distribution(p)
    return {
        "type": "score",
        "score": _round(sum(i * pi for i, pi in enumerate(p))),
        "confidence": _round(score_confidence(p)),
        "legend": {str(i): level for i, level in enumerate(levels)},
        "probabilities": {str(i): r for i, r in enumerate(rounded)},
    }


def box_answer(top: float, bottom: float, left: float, right: float, confidence: float | None = None) -> dict[str, Any]:
    clip = lambda v: _round(min(1.0, max(0.0, float(v))))
    return {
        "type": "box",
        "box": {"top": clip(top), "bottom": clip(bottom), "left": clip(left), "right": clip(right)},
        "confidence": None if confidence is None else _round(confidence),
    }


def answer_for(question: Mapping[str, Any], raw: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble the wire answer for one question from an engine's raw output."""
    kind = question["type"]
    if kind == "noul":
        return noul_answer(raw["p_yes"])
    if kind == "choice":
        return choice_answer(list(question["criteria"].keys()), raw["probs"])
    if kind == "score":
        return score_answer(list(question["criteria"]), raw["probs"])
    if kind == "box":
        return box_answer(raw["top"], raw["bottom"], raw["left"], raw["right"], raw.get("confidence"))
    raise ValueError(f"unknown question type {kind!r}")
