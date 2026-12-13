import json
import pathlib

import pytest

from jev import readout as R

GOLDEN = pathlib.Path(__file__).parent.parent / "data" / "golden" / "playground_pairs.jsonl"


def test_choice_confidence_docs_examples():
    # https://docs.typesafe.ai/confidence : (0.6,0.3,0.1) and (0.6,0.2,0.2) both give 0.4
    assert R.choice_confidence([0.6, 0.3, 0.1]) == pytest.approx(0.4)
    assert R.choice_confidence([0.6, 0.2, 0.2]) == pytest.approx(0.4)
    # table: 2 options/0.75, 3 options/0.67, 10 options/0.55 -> 0.5
    assert R.choice_confidence([0.75, 0.25]) == pytest.approx(0.5)
    assert R.choice_confidence([0.67, 0.33, 0.0]) == pytest.approx(0.5, abs=0.01)  # docs table is approximate
    assert R.choice_confidence([0.55] + [0.05] * 9) == pytest.approx(0.5)


def test_score_confidence_docs_examples():
    assert R.score_confidence([0, 0.5, 0.5]) == pytest.approx(0.25)
    assert R.score_confidence([0.5, 0, 0.5]) == pytest.approx(0.0)
    assert round(R.score_confidence([0, 0.52, 0.48]), 2) == 0.28


def test_rounded_distribution_sums_to_one():
    for p in ([1 / 3, 1 / 3, 1 / 3], [0.005, 0.005, 0.99], [0.125] * 8, [0.3333, 0.3333, 0.3334]):
        r = R.round_distribution(p)
        assert round(sum(r), 10) == 1.0
        assert all(abs(a - b) <= 0.01 + 1e-9 for a, b in zip(r, p))


def test_degenerate_sizes():
    assert R.choice_answer(["only"], [0.3])["probabilities"] == {"only": 1.0}
    assert R.choice_answer(["only"], [0.3])["confidence"] == 1.0
    assert R.score_answer(["one"], [0.2])["score"] == 0.0


def test_recorded_jev_answers_are_self_consistent_under_our_formulas():
    """Rebuilding each recorded answer from its own probabilities reproduces confidence."""
    checked = 0
    for line in GOLDEN.read_text().splitlines():
        rec = json.loads(line)
        for key, ans in rec["response"]["answers"].items():
            q = rec["request"]["questions"][key]
            if ans["type"] == "choice":
                names = list(q["criteria"])
                ours = R.choice_answer(names, [ans["probabilities"][n] for n in names])
                assert ours["choice"] == ans["choice"]
                assert ours["probabilities"] == ans["probabilities"]
                assert abs(ours["confidence"] - ans["confidence"]) <= 0.01 + 1e-9
                checked += 1
            elif ans["type"] == "score":
                n = len(q["criteria"])
                ours = R.score_answer(q["criteria"], [ans["probabilities"][str(i)] for i in range(n)])
                assert ours["legend"] == ans["legend"]
                assert ours["probabilities"] == ans["probabilities"]
                assert abs(ours["confidence"] - ans["confidence"]) <= 0.01 + 1e-9
                assert abs(ours["score"] - ans["score"]) <= 0.03  # recorded score used unrounded p
                checked += 1
    assert checked >= 15
