"""Agreement metrics between two sets of typed answers.

The headline numbers follow the definitions TypeSafe publishes with its EvalSafe datasets:

* noul / choice:  1 - Jensen-Shannon divergence (base-2 logs; the divergence, not its root)
* score:          1 - |mean_a - mean_b| / rubric_range

We add plain-language companions: mean absolute error on P(yes), total variation, and
how often the two models pick the same option.
"""
from __future__ import annotations

import math
from typing import Sequence


def _norm(p: Sequence[float]) -> list[float]:
    s = float(sum(p))
    return [x / s for x in p] if s > 0 else [1.0 / len(p)] * len(p)


def jsd(p: Sequence[float], q: Sequence[float]) -> float:
    p, q = _norm(p), _norm(q)
    m = [(a + b) / 2 for a, b in zip(p, q)]

    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0)

    return max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))


def distribution_agreement(p: Sequence[float], q: Sequence[float]) -> float:
    return 1.0 - jsd(p, q)


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    p, q = _norm(p), _norm(q)
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def expected_level(p: Sequence[float]) -> float:
    p = _norm(p)
    return sum(i * x for i, x in enumerate(p))


def score_agreement(mean_a: float, mean_b: float, n_levels: int) -> float:
    rng = max(1, n_levels - 1)
    return 1.0 - abs(mean_a - mean_b) / rng


def argmax(p: Sequence[float]) -> int:
    return max(range(len(p)), key=lambda i: (p[i], -i))


class Tally:
    """Accumulates per-type agreement between a candidate and the reference answers."""

    def __init__(self):
        self.rows = {"noul": [], "choice": [], "score": []}

    def add(self, kind: str, ref: dict, cand: dict, n_options: int):
        """ref/cand: {"p_yes": x} | {"p": [...]} | {"score": x}"""
        if kind == "noul":
            a, b = ref["p_yes"], cand["p_yes"]
            self.rows["noul"].append({
                "agree": distribution_agreement([1 - a, a], [1 - b, b]), "abs": abs(a - b),
                "same": (a >= 0.5) == (b >= 0.5)})
        elif kind == "choice":
            self.rows["choice"].append({
                "agree": distribution_agreement(ref["p"], cand["p"]), "abs": total_variation(ref["p"], cand["p"]),
                "same": argmax(ref["p"]) == argmax(cand["p"])})
        elif kind == "score":
            ma = ref["score"] if "score" in ref else expected_level(ref["p"])
            mb = cand["score"] if "score" in cand else expected_level(cand["p"])
            row = {"agree": score_agreement(ma, mb, n_options), "abs": abs(ma - mb) / max(1, n_options - 1)}
            if "p" in ref and "p" in cand:
                row["same"] = argmax(ref["p"]) == argmax(cand["p"])
                row["dist"] = distribution_agreement(ref["p"], cand["p"])
            self.rows["score"].append(row)

    def summary(self) -> dict:
        out = {}
        for kind, rows in self.rows.items():
            if not rows:
                continue
            n = len(rows)
            same = [r["same"] for r in rows if "same" in r]
            out[kind] = {"n": n, "agreement": sum(r["agree"] for r in rows) / n,
                         "mean_abs_diff": sum(r["abs"] for r in rows) / n,
                         "same_pick": (sum(same) / len(same)) if same else None}
        if out:
            # TypeSafe's composite: equal-weight mean of the per-type means
            out["overall"] = sum(v["agreement"] for v in out.values()) / len(out)
        return out
