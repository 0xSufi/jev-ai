"""How wire questions become model branches (no weights needed)."""
import pytest

pytest.importorskip("torch")
from jev.model import plan, render  # noqa: E402


def test_noul_is_no_then_yes():
    p = plan({"type": "noul", "instructions": "Refund requested?", "criteria": {"true": "asks for money back", "false": None}})
    assert p.n == 2 and p.branches == [{"instr": "Refund requested?", "options": ["no", "yes: asks for money back"]}]


def test_choice_lists_options_in_the_callers_order():
    p = plan({"type": "choice", "criteria": {"b": "second letter", "a": None}})
    assert p.branches == [{"instr": "", "options": ["b: second letter", "a"]}]


def test_score_levels_are_judged_independently():
    """Jev judges each level on its own: one branch per level, and no branch shows a level's index or its neighbours."""
    p = plan({"type": "score", "instructions": "How severe?", "criteria": ["none", "minor", "major"]})
    assert p.n == 3 and len(p.branches) == 3
    for branch, level in zip(p.branches, ["none", "minor", "major"]):
        assert branch == {"instr": "How severe?", "options": ["no", f"yes: {level}"]}


def test_render_keeps_field_names():
    assert render({"order": {"id": 7, "paid": True}, "notes": ["a", "b"]}) == "order:\n  id: 7\n  paid: true\nnotes:\n  - a\n  - b"
