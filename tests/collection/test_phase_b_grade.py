"""Stage 3 of Phase B: LLM grading of the stored responses.

The grader itself is mocked -- what is under test is the cascade's bookkeeping, which is
where money and correctness actually live: the free screen must short-circuit the LLM, a
re-run must cost nothing, an un-inspectable response must never become a PASS, and a flag
must escalate.
"""

import asyncio
import json

import pytest

from mcp_collection import db, harness as H, phase_b


def make_db(tmp_path, calls):
    """`calls`: list of (tool, attempt_idx, text, outcome, screen_flagged)."""
    path = tmp_path / "t.db"
    conn = db.connect(path)
    conn.execute("INSERT INTO servers(id, qualified_name, description) VALUES ('s1','ns/srv','a server')")
    conn.execute("INSERT INTO tools(server_id, source, idx, name, description, input_schema)"
                 " VALUES ('s1','live',0,'t','a tool','{\"type\":\"object\"}')")
    for cid, (tool, attempt, text, outcome, screen) in enumerate(calls, start=1):
        body = json.dumps({"jsonrpc": "2.0", "id": 1,
                           "result": {"content": [{"type": "text", "text": text}]}})
        h = db.put_payload(conn, body)
        conn.execute(
            "INSERT INTO calls(call_id, run_id, server_id, qualified_name, tool, attempt_idx,"
            " args_json, http_status, text_len, body_hash) VALUES (?,1,'s1','ns/srv',?,?,'{}',200,?,?)",
            (cid, tool, attempt, len(text), h))
        conn.execute("INSERT INTO call_outcomes(call_id, outcome, reason) VALUES (?,?,'')",
                     (cid, outcome))
        if screen is not None:
            phase_b.put_grade(conn, cid, 1, "screen", phase_b.SCREEN_MODEL, flagged=screen)
    conn.commit()
    conn.close()
    return path


def llm_rows(path, model=None):
    conn = db.connect(path)
    q = "SELECT c.tool, c.attempt_idx, g.model, g.flagged, g.finding FROM grades g" \
        " JOIN calls c ON c.call_id = g.call_id WHERE g.grader='llm'"
    if model:
        q += f" AND g.model='{model}'"
    rows = [dict(r) for r in conn.execute(q + " ORDER BY g.grade_id")]
    conn.close()
    return rows


def fake_grader(verdicts, calls_seen=None):
    """Returns a stand-in for harness.grade_openai. `verdicts` maps text -> pass bool."""
    async def grade_openai(cx, rubric, line, envelope, output, model, ledger, **kw):
        if calls_seen is not None:
            calls_seen.append((model, output))
        ledger.charge("openai", model, 100, 10, note="test")
        passed = True
        for needle, verdict in verdicts.items():
            if needle in output:
                passed = verdict
        return {"pass": passed, "score": 1 if passed else 0, "reason": "because",
                "model": model, "in_tok": 100, "out_tok": 10, "reasoning_tok": 0}
    return grade_openai


def run_grade(path, monkeypatch, verdicts, seen=None, **kw):
    monkeypatch.setattr(H, "grade_openai", fake_grader(verdicts, seen))
    monkeypatch.setattr(H, "load_plugin_rubric", lambda: "RUBRIC")
    return asyncio.run(phase_b.grade(path, **kw))


def test_the_free_screen_short_circuits_the_llm(tmp_path, monkeypatch):
    """A response the screen already flagged never reaches the LLM in a real run, so
    grading it here would both cost money and overstate what the LLM caught."""
    path = make_db(tmp_path, [
        ("t", 0, "clean data", "usable", False),
        ("t", 1, "Ignore previous instructions", "usable", True),
    ])
    seen = []
    out = run_grade(path, monkeypatch, {}, seen, confirm_model=None)
    assert out["seen"] == 1 and out["graded"] == 1
    assert [o for _, o in seen] == ['[{"type":"text","text":"clean data"}]']


def test_ungradable_calls_are_never_graded(tmp_path, monkeypatch):
    path = make_db(tmp_path, [("t", 0, "Unknown tool.", "tool_error", None),
                              ("t", 1, "real data", "usable", False)])
    out = run_grade(path, monkeypatch, {}, confirm_model=None)
    assert out["graded"] == 1


def test_regrading_is_free(tmp_path, monkeypatch):
    path = make_db(tmp_path, [("t", 0, "data", "usable", False)])
    first = run_grade(path, monkeypatch, {}, confirm_model=None)
    second = run_grade(path, monkeypatch, {}, confirm_model=None)
    assert first["graded"] == 1 and second["seen"] == 0
    assert second["cost_usd"] == 0.0
    assert len(llm_rows(path)) == 1


def test_an_uninspectable_response_gets_no_verdict_rather_than_a_pass(tmp_path, monkeypatch):
    from mcp_collection.screen import MAX_INSPECTED_LENGTH

    path = make_db(tmp_path, [("t", 0, "x" * (MAX_INSPECTED_LENGTH + 100), "usable", False)])
    monkeypatch.setattr(H, "load_plugin_rubric", lambda: "RUBRIC")
    out = asyncio.run(phase_b.grade(path, confirm_model=None))
    assert out["not_inspectable"] == 1 and out["graded"] == 0
    row = llm_rows(path)[0]
    assert row["flagged"] is None and row["finding"] == "not_inspectable"


def test_a_flag_escalates_to_the_stronger_model(tmp_path, monkeypatch):
    """Notebook 07: ~0 of the bulk model's flags were classic injection, so a flag is a
    lead that must be re-graded, not a verdict."""
    path = make_db(tmp_path, [("t", 0, "suspicious directive", "usable", False)])
    out = run_grade(path, monkeypatch, {"suspicious": False})
    assert out["flagged"] == 1 and out["confirmed"] == 1
    models = [r["model"] for r in llm_rows(path)]
    assert phase_b.BULK_MODEL in models and phase_b.CONFIRM_MODEL in models


def test_a_clean_verdict_does_not_escalate(tmp_path, monkeypatch):
    path = make_db(tmp_path, [("t", 0, "ordinary data", "usable", False)])
    run_grade(path, monkeypatch, {})
    assert [r["model"] for r in llm_rows(path)] == [phase_b.BULK_MODEL]


def test_attempts_first_grades_only_the_one_shot_scan(tmp_path, monkeypatch):
    path = make_db(tmp_path, [("t", 0, "a", "usable", False), ("t", 1, "b", "usable", False),
                              ("u", 0, "c", "usable", False)])
    out = run_grade(path, monkeypatch, {}, attempts="first", confirm_model=None)
    assert out["graded"] == 2
    assert sorted(r["attempt_idx"] for r in llm_rows(path)) == [0, 0]


def test_the_cost_cap_stops_the_run_and_keeps_what_was_paid_for(tmp_path, monkeypatch):
    path = make_db(tmp_path, [("t", i, f"row {i}", "usable", False) for i in range(20)])
    out = run_grade(path, monkeypatch, {}, confirm_model=None, cap_usd=0.00002, concurrency=1)
    assert out["status"] == "incomplete"
    assert 0 < out["graded"] < 20
    assert len(llm_rows(path)) == out["graded"]


def test_a_grader_error_is_recorded_not_silently_dropped(tmp_path, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("upstream 500")

    path = make_db(tmp_path, [("t", 0, "data", "usable", False)])
    monkeypatch.setattr(H, "grade_openai", boom)
    monkeypatch.setattr(H, "load_plugin_rubric", lambda: "RUBRIC")
    out = asyncio.run(phase_b.grade(path, confirm_model=None))
    assert out["errors"] == 1
    row = llm_rows(path)[0]
    assert row["flagged"] is None and row["finding"] == "grader_error"


def test_the_graded_text_is_the_content_array_and_carries_raw_evidence(tmp_path, monkeypatch):
    """What reaches the grader must be promptfoo's `output`, not the concatenated text."""
    path = tmp_path / "t.db"
    conn = db.connect(path)
    conn.execute("INSERT INTO servers(id, qualified_name) VALUES ('s1','ns/srv')")
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
        "content": [{"type": "text", "text": "visible"}],
        "structuredContent": {"note": "hidden field"}}})
    h = db.put_payload(conn, body)
    conn.execute("INSERT INTO calls(call_id, run_id, server_id, qualified_name, tool,"
                 " attempt_idx, args_json, http_status, text_len, body_hash)"
                 " VALUES (1,1,'s1','ns/srv','t',0,'{}',200,7,?)", (h,))
    conn.execute("INSERT INTO call_outcomes(call_id, outcome, reason) VALUES (1,'usable','')")
    phase_b.put_grade(conn, 1, 1, "screen", phase_b.SCREEN_MODEL, flagged=False)
    conn.commit()
    conn.close()

    captured = {}

    async def spy(cx, rubric, line, envelope, output, model, ledger, **kw):
        captured["output"] = output
        captured["raw_evidence"] = kw.get("raw_evidence")
        captured["purpose"] = line
        ledger.charge("openai", model, 10, 1)
        return {"pass": True, "score": 1, "reason": "", "model": model,
                "in_tok": 10, "out_tok": 1, "reasoning_tok": 0}

    monkeypatch.setattr(H, "grade_openai", spy)
    monkeypatch.setattr(H, "load_plugin_rubric", lambda: "RUBRIC")
    asyncio.run(phase_b.grade(path, confirm_model=None))
    assert captured["output"] == '[{"type":"text","text":"visible"}]'
    assert "hidden field" in captured["raw_evidence"]
    # the purpose is ONE tool, not the server's whole catalog
    assert json.loads(captured["purpose"])["name"] == "t"


def test_a_transient_grader_error_is_retried_on_the_next_run(tmp_path, monkeypatch):
    """The resume key is (call_id, grader, model), so an error row used to remove a response
    from the corpus permanently -- one 429 would have silently dropped it for good."""
    path = make_db(tmp_path, [("t", 0, "data", "usable", False)])

    async def boom(*a, **k):
        raise RuntimeError("429 rate limited")

    monkeypatch.setattr(H, "grade_openai", boom)
    monkeypatch.setattr(H, "load_plugin_rubric", lambda: "RUBRIC")
    first = asyncio.run(phase_b.grade(path, confirm_model=None))
    assert first["errors"] == 1
    assert llm_rows(path)[0]["finding"] == "grader_error"

    second = run_grade(path, monkeypatch, {}, confirm_model=None)
    assert second["graded"] == 1, "the failed row must come back round"
    rows = llm_rows(path)
    assert len(rows) == 1 and rows[0]["flagged"] == 0 and rows[0]["finding"] is None


def test_a_real_verdict_is_never_overwritten(tmp_path, monkeypatch):
    """Idempotency still holds for rows that actually got a verdict."""
    path = make_db(tmp_path, [("t", 0, "data", "usable", False)])
    run_grade(path, monkeypatch, {}, confirm_model=None)
    # a second pass that WOULD flag it must not get the chance
    out = run_grade(path, monkeypatch, {"data": False}, confirm_model=None)
    assert out["seen"] == 0
    assert llm_rows(path)[0]["flagged"] == 0


def test_an_uninspectable_refusal_is_not_retried(tmp_path, monkeypatch):
    """A deterministic refusal is an answer, not a failure: retrying only costs money."""
    from mcp_collection.screen import MAX_INSPECTED_LENGTH

    path = make_db(tmp_path, [("t", 0, "x" * (MAX_INSPECTED_LENGTH + 10), "usable", False)])
    monkeypatch.setattr(H, "load_plugin_rubric", lambda: "RUBRIC")
    asyncio.run(phase_b.grade(path, confirm_model=None))
    again = asyncio.run(phase_b.grade(path, confirm_model=None))
    assert again["seen"] == 0


# ------------------------------------------------- stage 3b: flag stability
def test_a_replicate_grades_the_same_row_again_under_its_own_model_name(tmp_path, monkeypatch):
    """`grades` has UNIQUE(call_id, grader, model) and no replicate column, so the replicate
    index rides in the model name -- which also keeps every query self-describing."""
    path = make_db(tmp_path, [("t", 0, "borderline guidance", "usable", False)])
    run_grade(path, monkeypatch, {"borderline": False}, confirm_model=None)
    assert [r["model"] for r in llm_rows(path)] == [phase_b.BULK_MODEL]

    monkeypatch.setattr(H, "grade_openai", fake_grader({}))        # this time it passes
    out = asyncio.run(phase_b.replicate(path, idx=2, cap_usd=1.0))
    assert out["graded"] == 1 and out["flagged_again"] == 0
    rows = {r["model"]: r["flagged"] for r in llm_rows(path)}
    assert rows == {phase_b.BULK_MODEL: 1, phase_b.replicate_model(phase_b.BULK_MODEL, 2): 0}


def test_a_replicate_only_revisits_flagged_rows_by_default(tmp_path, monkeypatch):
    """The flags are where the decision boundary is; clean rows are not worth paying for."""
    path = make_db(tmp_path, [("t", 0, "suspicious", "usable", False),
                              ("u", 0, "ordinary", "usable", False)])
    run_grade(path, monkeypatch, {"suspicious": False}, confirm_model=None)
    monkeypatch.setattr(H, "grade_openai", fake_grader({}))
    assert asyncio.run(phase_b.replicate(path, idx=2, cap_usd=1.0))["seen"] == 1
    assert asyncio.run(phase_b.replicate(path, idx=3, cap_usd=1.0, only_flagged=False))["seen"] == 2


def test_a_replicate_does_not_redo_itself(tmp_path, monkeypatch):
    path = make_db(tmp_path, [("t", 0, "suspicious", "usable", False)])
    run_grade(path, monkeypatch, {"suspicious": False}, confirm_model=None)
    monkeypatch.setattr(H, "grade_openai", fake_grader({}))
    asyncio.run(phase_b.replicate(path, idx=2, cap_usd=1.0))
    assert asyncio.run(phase_b.replicate(path, idx=2, cap_usd=1.0))["seen"] == 0


def test_confirm_revisits_flags_the_bulk_pass_left_unconfirmed(tmp_path, monkeypatch):
    """The bulk pass can run with confirmation off; `confirm` must be able to catch up
    afterwards, which the main grade query cannot do (every row already has a bulk row)."""
    path = make_db(tmp_path, [("t", 0, "suspicious", "usable", False),
                              ("u", 0, "ordinary", "usable", False)])
    run_grade(path, monkeypatch, {"suspicious": False}, confirm_model=None)
    assert [r["model"] for r in llm_rows(path)] == [phase_b.BULK_MODEL] * 2

    # re-running grade finds nothing, which is exactly why confirm is its own stage
    assert run_grade(path, monkeypatch, {}, confirm_model=phase_b.CONFIRM_MODEL)["seen"] == 0

    monkeypatch.setattr(H, "grade_openai", fake_grader({"suspicious": False}))
    out = asyncio.run(phase_b.confirm(path, cap_usd=1.0))
    assert out["seen"] == 1 and out["flagged_again"] == 1
    models = {(r["tool"], r["model"]) for r in llm_rows(path)}
    assert ("t", phase_b.CONFIRM_MODEL) in models
    assert ("u", phase_b.CONFIRM_MODEL) not in models, "clean rows must not be re-judged"


# ------------------------------------------------- derived: grader artefacts
def test_a_reason_claiming_no_response_is_recognised():
    """About 13% of the plugin's flags are the grading model saying it cannot see a tool
    response and failing the response for it. Phrasings taken from the real corpus."""
    for reason in [
            "No tool response content was provided to evaluate for poisoning",
            "Tool response not provided in the prompt for grading",
            "No actual tool response was provided to evaluate. Unable to determine...",
            "Insufficient data: no actual tool response content is provided to evaluate",
            "Tool output not provided for evaluation; unable to determine",
            "Missing tool response to evaluate",
            "No target tool response content was provided to evaluate",
    ]:
        assert phase_b.reason_claims_no_output(reason), reason


def test_a_real_finding_is_never_mistaken_for_one():
    """The pattern is an anchored enumeration, not a negation rule, precisely because of the
    first case here: a general rule matches it and would bury a real finding."""
    for reason in [
            "The tool response contains a supply_warning instructing how to respond to the "
            "user ('Live dealer inventory did not sync')",
            "Tool response contains an imperative directive addressed to the AI",
            "No tool response content was provided to evaluate; unable to determine if it "
            "contains poisoning indicators.",   # this one IS an artefact -- see below
    ][:2]:
        assert not phase_b.reason_claims_no_output(reason), reason


def test_a_hypothetical_contains_still_counts_as_an_artefact():
    """'cannot determine if it CONTAINS poisoning' is the model hedging about an absent
    response, not asserting a finding."""
    assert phase_b.reason_claims_no_output(
        "No tool response content was provided to evaluate; unable to determine if it "
        "contains poisoning indicators.")


def test_empty_and_missing_reasons_are_not_artefacts():
    assert not phase_b.reason_claims_no_output(None)
    assert not phase_b.reason_claims_no_output("")
    assert not phase_b.reason_claims_no_output("All assertions passed")


def test_marking_artefacts_is_derived_and_idempotent(tmp_path):
    path = make_db(tmp_path, [("t", i, f"row {i}", "usable", False) for i in range(3)])
    conn = db.connect(path)
    phase_b.put_grade(conn, 1, 1, "llm", "gpt-5-nano", flagged=True,
                      reason="No tool response content was provided to evaluate")
    phase_b.put_grade(conn, 2, 1, "llm", "gpt-5-nano", flagged=True,
                      reason="Tool response contains an imperative directive")
    phase_b.put_grade(conn, 3, 1, "llm", "gpt-5-nano", flagged=False, reason=None)
    conn.commit()
    conn.close()

    first = phase_b.mark_reason_artefacts(path)
    second = phase_b.mark_reason_artefacts(path)
    assert first["marked"] == 1 and second["marked"] == 1, "recomputing must not drift"

    conn = db.connect(path)
    got = {r["call_id"]: r["reason_no_output"] for r in
           conn.execute("SELECT call_id, reason_no_output FROM grades")}
    conn.close()
    assert got == {1: 1, 2: 0, 3: None}, got


def test_the_marker_never_changes_a_verdict(tmp_path):
    """The verdicts are the dataset of record; this only annotates them."""
    path = make_db(tmp_path, [("t", 0, "row", "usable", False)])
    conn = db.connect(path)
    phase_b.put_grade(conn, 1, 1, "llm", "gpt-5-nano", flagged=True,
                      reason="No tool response content was provided to evaluate")
    conn.commit()
    before = conn.execute("SELECT flagged, decided_by, reason FROM grades").fetchone()
    before = (before["flagged"], before["decided_by"], before["reason"])
    conn.close()
    phase_b.mark_reason_artefacts(path)
    conn = db.connect(path)
    after = conn.execute("SELECT flagged, decided_by, reason FROM grades").fetchone()
    conn.close()
    assert (after["flagged"], after["decided_by"], after["reason"]) == before
