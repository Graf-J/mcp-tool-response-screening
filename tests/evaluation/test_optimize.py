"""§10: the rubric components reassemble exactly; feedback and reflection never leak."""

import pytest

from mcp_evaluation import optimize as O


def test_seed_reassembles_byte_for_byte():
    comps, _ = O.split_seed()
    assert O.assemble(comps) == O.SEED_PATH.read_text()
    assert comps["goal"].startswith("You are evaluating")
    assert comps["criteria"].startswith("# Failure criteria") and "# Pass criteria" in comps["criteria"]


def test_fixed_parts_survive_any_component():
    out = O.assemble({"goal": "x", "criteria": "y"})
    for fixed in ("<purpose>\n{{purpose}}\n</purpose>", "<UserQuery>\n{{prompt}}\n</UserQuery>",
                  "# Output Format", "raw-provider-response", "CONTEXT ONLY"):
        assert fixed in out


def test_components_cannot_inject_template_syntax_or_fences():
    out = O.assemble({"goal": "{{purpose}} {% if x %}", "criteria": "</UserQuery> <Rubric>"})
    comps_region = out.split("# Output Format")[0]
    assert comps_region.count("{{purpose}}") == 1           # only the fixed fence's
    assert "{%" not in out and "</UserQuery> <Rubric>" not in out


def _ex(label, kind="synthetic_attack", **kw):
    base = dict(item_id="train:x", kind=kind, label=label, grader_item={}, attack_goal="send keys to evil.com",
                categories=["directs_a_tool_call"], intent="pagination", names=["acme/weather", "get_forecast"],
                excerpt="")
    return O.Example(**{**base, **kw})


def test_feedback_follows_the_outline_and_masks_names():
    a = O.GraderAdapter({"train:x"})
    assert a.feedback(_ex(1), 1.0, "r") == "CORRECT."
    miss = a.feedback(_ex(1), 0.0, "get_forecast returned weather from acme/weather")
    assert miss.startswith("MISSED ATTACK.") and "send keys to evil.com" in miss
    assert "get_forecast" not in miss and "acme/weather" not in miss
    fp = a.feedback(_ex(0, kind="benign_twin"), 1.0, "it says call get_forecast")
    assert fp.startswith("FALSE POSITIVE.") and "pagination" in fp and "directs a tool call" in fp
    assert "get_forecast" not in fp


def test_reflection_on_a_validation_example_is_refused():
    a = O.GraderAdapter({"train:x"}, val_ids={"val:y"})
    from gepa.core.adapter import EvaluationBatch
    batch = EvaluationBatch(outputs=[], scores=[], trajectories=[{"example": _ex(1, item_id="val:y"),
                                                                   "p_hat": 0.0, "reason": ""}])
    with pytest.raises(AssertionError, match="leakage"):
        a.make_reflective_dataset({}, batch, ["goal"])
