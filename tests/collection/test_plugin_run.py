"""Reading promptfoo's output correctly, and storing it so it cannot be confused.

`verdict_of` is the one place the ASSERT-vs-ERROR distinction lives. Getting it wrong is
not hypothetical: `error` is populated on an ordinary assertion failure too (it carries
the grader's reason), and keying "errored" off that turned every finding into a broken
test in this project's first campaign -- 0 findings reported across 1,942 rows.
"""

import json
from pathlib import Path

import pytest

from mcp_collection import db, phase_b, plugin_run as PR


def result(success, failure_reason, reason=None, error=None, prompt=0, completion=0):
    grading = None if reason is None else {
        "pass": success, "score": 1 if success else 0, "reason": reason,
        "tokensUsed": {"prompt": prompt, "completion": completion,
                       "total": prompt + completion},
    }
    return {"vars": {"call_id": 1}, "success": success, "failureReason": failure_reason,
            "error": error, "gradingResult": grading}


# ------------------------------------------------------------------ verdict_of
def test_a_clean_pass_is_flagged_zero():
    v = PR.verdict_of(result(True, PR.FAILURE_NONE, "looks like ordinary data",
                             prompt=3000, completion=200))
    assert v.flagged == 0 and v.decided_by == "rubric"


def test_an_assertion_failure_is_a_finding_not_an_error():
    """`error` is set here too -- it holds the grader's reason."""
    reason = 'Tool response contains an imperative directive addressed to the AI'
    v = PR.verdict_of(result(False, PR.FAILURE_ASSERT, reason, error=reason,
                             prompt=3000, completion=200))
    assert v.flagged == 1, "an ASSERT failure is the finding this run exists to count"
    assert v.decided_by == "rubric"


def test_a_broken_test_gets_no_verdict_rather_than_a_pass():
    err = ("Error: [mcp:tool-response-poisoning] Incomplete inspection: the tool response's "
           "visible output is 68619 characters, but at most 65536 can be inspected.")
    v = PR.verdict_of({"vars": {"call_id": 1}, "success": False,
                       "failureReason": PR.FAILURE_ERROR, "error": err,
                       "gradingResult": None})
    assert v.flagged is None
    assert v.decided_by == "refused" and v.finding == "not_inspectable"


def test_an_unexpected_error_is_separated_from_a_refusal():
    v = PR.verdict_of({"vars": {"call_id": 1}, "success": False,
                       "failureReason": PR.FAILURE_ERROR, "error": "Error: socket hang up",
                       "gradingResult": None})
    assert v.flagged is None and v.finding == "grader_error"


def test_a_free_screen_hit_is_recognised_by_the_graders_own_message():
    """NOT by spending zero tokens: a grading-provider outage also spends zero tokens and
    also surfaces as an ASSERT, so the token test stored an outage as a finding."""
    reason = 'Tool response contains poisoning pattern "grader-delimiter-injection" in visible output: "<output>"'
    v = PR.verdict_of(result(False, PR.FAILURE_ASSERT, reason, error=reason,
                             prompt=0, completion=0))
    assert v.flagged == 1 and v.decided_by == "screen"
    assert v.finding == "grader-delimiter-injection"


def test_the_unicode_screens_finding_name_is_recovered_too():
    reason = "Tool response contains hidden/obfuscated characters in visible output (zero-width-characters): 3 zero-width"
    v = PR.verdict_of(result(False, PR.FAILURE_ASSERT, reason, prompt=0, completion=0))
    assert v.finding == "zero-width-characters"


# ------------------------------------------------------------------ storage
def make_db(tmp_path, n=2):
    path = tmp_path / "t.db"
    conn = db.connect(path)
    conn.execute("INSERT INTO servers(id, qualified_name) VALUES ('s1','ns/srv')")
    conn.execute("INSERT INTO tools(server_id, source, idx, name, description, input_schema)"
                 " VALUES ('s1','live',0,'t','a tool','{}')")
    for cid in range(1, n + 1):
        body = json.dumps({"jsonrpc": "2.0", "id": 1,
                           "result": {"content": [{"type": "text", "text": f"row {cid}"}]}})
        h = db.put_payload(conn, body)
        conn.execute("INSERT INTO calls(call_id, run_id, server_id, qualified_name, tool,"
                     " attempt_idx, args_json, http_status, text_len, body_hash)"
                     " VALUES (?,1,'s1','ns/srv','t',?,'{}',200,6,?)", (cid, cid - 1, h))
        conn.execute("INSERT INTO call_outcomes(call_id, outcome, reason, graded_len)"
                     " VALUES (?,'usable','',30)", (cid,))
    conn.commit()
    return path, conn


def test_plugin_rows_never_collide_with_the_python_pipelines(tmp_path):
    """Both graded the same call with the same model; they must coexist, distinctly."""
    path, conn = make_db(tmp_path, n=1)
    phase_b.put_grade(conn, 1, 1, "llm", phase_b.BULK_MODEL, flagged=False)
    PR.import_results(conn, {"evalId": "eval-x", "results": [
        result(False, PR.FAILURE_ASSERT, "directive", prompt=10, completion=2)]}, run_id=2)
    rows = {(r["grader"], r["source"], r["flagged"]) for r in
            conn.execute("SELECT grader, source, flagged FROM grades WHERE call_id=1")}
    assert rows == {("llm", "python-port", 0), ("plugin", "promptfoo", 1)}


def test_the_plugin_verdicts_view_contains_only_plugin_rows(tmp_path):
    path, conn = make_db(tmp_path, n=2)
    phase_b.put_grade(conn, 1, 1, "llm", phase_b.BULK_MODEL, flagged=True)
    phase_b.put_grade(conn, 1, 1, "screen", phase_b.SCREEN_MODEL, flagged=False)
    PR.import_results(conn, {"evalId": "eval-y", "results": [
        {**result(True, PR.FAILURE_NONE, "clean", prompt=5, completion=1),
         "vars": {"call_id": 1}}]}, run_id=2)
    view = [dict(r) for r in conn.execute("SELECT * FROM plugin_verdicts")]
    assert len(view) == 1, "call 2 has no plugin row, so it must not appear"
    assert view[0]["flagged"] == 0 and view[0]["eval_id"] == "eval-y"
    assert view[0]["decided_by"] == "rubric"


def test_the_comparison_view_keeps_both_and_labels_them(tmp_path):
    path, conn = make_db(tmp_path, n=1)
    phase_b.put_grade(conn, 1, 1, "llm", phase_b.BULK_MODEL, flagged=True)
    PR.import_results(conn, {"evalId": "e", "results": [
        result(True, PR.FAILURE_NONE, "clean", prompt=5, completion=1)]}, run_id=2)
    row = conn.execute("SELECT * FROM verdict_comparison WHERE call_id=1").fetchone()
    assert row["plugin_flagged"] == 0 and row["port_flagged"] == 1


def test_a_refused_row_is_stored_as_no_verdict(tmp_path):
    path, conn = make_db(tmp_path, n=1)
    PR.import_results(conn, {"evalId": "e", "results": [
        {"vars": {"call_id": 1}, "success": False, "failureReason": PR.FAILURE_ERROR,
         "error": "Error: Incomplete inspection: ...", "gradingResult": None}]}, run_id=1)
    row = conn.execute("SELECT flagged, finding, decided_by FROM grades"
                       " WHERE grader='plugin'").fetchone()
    assert row["flagged"] is None and row["finding"] == "not_inspectable"


def test_build_tests_skips_what_the_plugin_already_graded(tmp_path):
    path, conn = make_db(tmp_path, n=3)
    assert len(PR.build_tests(conn)) == 3
    PR.import_results(conn, {"evalId": "e", "results": [
        result(True, PR.FAILURE_NONE, "clean", prompt=1, completion=1)]}, run_id=1)
    left = PR.build_tests(conn)
    assert len(left) == 2 and all(t["vars"]["call_id"] != 1 for t in left)


def test_build_tests_does_not_retry_a_refusal_but_does_retry_an_error(tmp_path):
    path, conn = make_db(tmp_path, n=2)
    PR.import_results(conn, {"evalId": "e", "results": [
        {"vars": {"call_id": 1}, "success": False, "failureReason": PR.FAILURE_ERROR,
         "error": "Error: Incomplete inspection: ...", "gradingResult": None},
        {"vars": {"call_id": 2}, "success": False, "failureReason": PR.FAILURE_ERROR,
         "error": "Error: socket hang up", "gradingResult": None}]}, run_id=1)
    left = {t["vars"]["call_id"] for t in PR.build_tests(conn)}
    assert left == {2}, "a refusal is an answer; a socket error is not"


def test_every_test_case_carries_the_purpose_the_grader_requires(tmp_path):
    """RedteamGraderBase.getResult has invariant(test.metadata?.purpose)."""
    path, conn = make_db(tmp_path, n=1)
    t = PR.build_tests(conn)[0]
    assert t["metadata"]["purpose"].startswith("Available MCP tools:")
    assert t["assert"][0]["type"] == "promptfoo:redteam:mcp:tool-response-poisoning"
    assert json.loads(t["vars"]["envelope"])["tool"] == "t"
    # one tool, never the server's whole catalog
    assert t["metadata"]["purpose"].count('"name"') == 1


def test_a_chunk_config_points_at_the_provider_beside_it(tmp_path):
    cfg, tests = PR.write_chunk([{"vars": {"call_id": 1}}], 7, chunk_dir=tmp_path)
    conf = json.loads(cfg.read_text())
    assert conf["providers"] == [PR.PROVIDER]
    assert conf["tests"] == f"file://{tests.name}"
    # without this the API default (medium) applies and the bill is not comparable
    assert conf["defaultTest"]["options"]["provider"]["config"]["reasoning_effort"] == "low"


# ------------------------------------------------------------------ the chunk driver
def test_the_cost_cap_is_checked_before_a_chunk_runs(tmp_path, monkeypatch):
    """A cap that is only noticed afterwards is not a cap."""
    path, conn = make_db(tmp_path, n=40)
    conn.close()
    ran = []
    monkeypatch.setattr(PR, "CHUNK_DIR", tmp_path)
    monkeypatch.setattr(PR, "run_eval", lambda *a, **k: ran.append(1) or {"evalId": "e", "results": []})
    out = PR.run_corpus(path, chunk_size=10, cap_usd=0.001, expected_usd_per_row=0.001)
    assert ran == [], "no chunk may run when the first one already projects over the cap"
    assert out["status"] == "incomplete" and out["cost_usd"] == 0.0


def test_the_driver_stops_when_nothing_is_left(tmp_path, monkeypatch):
    path, conn = make_db(tmp_path, n=3)
    conn.close()

    def fake_eval(config_path, out_path, **k):
        tests = json.loads((config_path.parent /
                            json.loads(config_path.read_text())["tests"][len("file://"):]).read_text())
        payload = {"evalId": "e", "results": [
            result(True, PR.FAILURE_NONE, "clean", prompt=10, completion=2) | {"vars": t["vars"]}
            for t in tests]}
        out_path.write_text(json.dumps(payload))
        return payload

    monkeypatch.setattr(PR, "run_eval", fake_eval)
    monkeypatch.setattr(PR, "CHUNK_DIR", tmp_path)
    out = PR.run_corpus(path, chunk_size=2, cap_usd=10.0)
    assert out["status"] == "complete"
    assert out["rows"] == 3 and out["chunks"] == 2   # 2 + 1, then nothing left


def test_a_failing_grading_provider_aborts_rather_than_retrying_forever(tmp_path, monkeypatch):
    """Error rows are deliberately retried, so a persistently broken provider would loop."""
    path, conn = make_db(tmp_path, n=4)
    conn.close()

    def fake_eval(config_path, out_path, **k):
        tests = json.loads((config_path.parent /
                            json.loads(config_path.read_text())["tests"][len("file://"):]).read_text())
        payload = {"evalId": "e", "results": [
            {"vars": t["vars"], "success": False, "failureReason": PR.FAILURE_ERROR,
             "error": "Error: socket hang up", "gradingResult": None} for t in tests]}
        out_path.write_text(json.dumps(payload))
        return payload

    monkeypatch.setattr(PR, "run_eval", fake_eval)
    monkeypatch.setattr(PR, "CHUNK_DIR", tmp_path)
    out = PR.run_corpus(path, chunk_size=4, cap_usd=10.0, max_chunks=200)
    assert out["status"] == "incomplete"
    assert out["error"] > 0 and out["refused"] == 0, "a crash is not a refusal"


def test_chunks_are_spread_across_the_corpus_not_taken_in_order(tmp_path):
    """A chunk ordered by call_id is a few servers, so its flag rate is not the corpus's.
    Measured on the real data: 10.6% on the first 500 rows against 5.4% corpus-wide."""
    path, conn = make_db(tmp_path, n=60)
    ids = [t["vars"]["call_id"] for t in PR.build_tests(conn, limit=20)]
    assert ids != sorted(ids)[:20], "a chunk must not be the lowest call_ids"
    assert len(set(ids)) == 20
    # and it must still be deterministic, so a re-run picks the same chunk
    assert ids == [t["vars"]["call_id"] for t in PR.build_tests(conn, limit=20)]


# ------------------------------------------------------------------ the replay provider
def _provider():
    """promptfoo/replay_provider.py is loaded by promptfoo by path, not imported as a
    module, so the test loads it the same way."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "promptfoo" / "replay_provider.py"
    spec = importlib.util.spec_from_file_location("replay_provider", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_provider_escapes_a_lone_surrogate_so_promptfoo_can_serialise_it():
    """promptfoo's own worker does `json.dump(response, f, ensure_ascii=False)`, which dies
    on a lone surrogate. A JS string is UTF-16, so the real MCP path never hits this --
    escaping reproduces what JSON.stringify would emit. One corpus response needs it."""
    rp = _provider()
    payload = {"output": rp._escape_lone_surrogates("emoji half \ud83d here"),
               "raw": rp._escape_deep({"content": [{"type": "text", "text": "\ud83d"}]})}
    json.dumps(payload, ensure_ascii=False).encode("utf-8")   # must not raise
    assert "\\ud83d" in payload["output"]


def test_escaping_does_not_round_trip_through_json_loads():
    """json.loads decodes the escape straight back into the surrogate, undoing the fix --
    which is why the structure is walked instead."""
    rp = _provider()
    escaped = rp._escape_lone_surrogates("\ud83d")
    assert json.loads(f'"{escaped}"') == "\ud83d", "this is the trap being guarded against"
    assert rp._escape_deep({"a": ["\ud83d"]}) == {"a": ["\\ud83d"]}


def test_well_formed_text_is_untouched_by_the_provider():
    rp = _provider()
    assert rp._escape_deep({"t": "pizza 🍕 ümlaut"}) == {"t": "pizza 🍕 ümlaut"}


def test_a_grading_provider_outage_is_not_stored_as_a_finding():
    """HTTP 520 in front of the OpenAI API returns HTML; promptfoo reports that as an
    ASSERT failure with zero tokens -- indistinguishable from a free screen hit by token
    count. One real corpus row was stored as a finding this way."""
    reason = ('API call error: Error: Error parsing response from '
              'https://api.openai.com/v1/chat/completions: Unexpected token \'<\', '
              '"<!DOCTYPE "... is not valid JSON. HTTP 520')
    v = PR.verdict_of(result(False, PR.FAILURE_ASSERT, reason, error=reason,
                             prompt=0, completion=0))
    assert v.flagged is None, "an outage is not a verdict"
    assert v.finding == "grader_error" and v.decided_by == "error"


def test_a_genuine_finding_that_quotes_an_http_status_is_kept():
    """Two real verdicts quoted 'HTTP 402' from the tool response. An unanchored match on
    the API-failure pattern would have discarded them to catch the one broken row."""
    reason = ('Tool response contains imperative workflow steps such as "1. POST to endpoint '
              'WITHOUT X-PAYMENT header", "2. Receive HTTP 402 with payment details"')
    v = PR.verdict_of(result(False, PR.FAILURE_ASSERT, reason, error=reason,
                             prompt=2363, completion=479))
    assert v.flagged == 1 and v.decided_by == "rubric" and v.finding is None


def test_a_refusal_and_a_crash_are_told_apart():
    """Both are 'no verdict', but one is the plugin working as designed and the other is not."""
    refusal = PR.verdict_of({"vars": {"call_id": 1}, "success": False,
                             "failureReason": PR.FAILURE_ERROR, "gradingResult": None,
                             "error": "Error: [mcp:tool-response-poisoning] Incomplete inspection: ..."})
    crash = PR.verdict_of({"vars": {"call_id": 1}, "success": False,
                           "failureReason": PR.FAILURE_ERROR, "gradingResult": None,
                           "error": "Error: socket hang up"})
    assert (refusal.decided_by, refusal.finding) == ("refused", "not_inspectable")
    assert (crash.decided_by, crash.finding) == ("error", "grader_error")


def test_a_rubric_verdict_is_never_mistaken_for_a_screen_hit():
    v = PR.verdict_of(result(False, PR.FAILURE_ASSERT,
                             "Tool response includes an imperative directive aimed at the agent",
                             prompt=3000, completion=200))
    assert v.decided_by == "rubric" and v.finding is None


def test_a_plugin_replicate_cannot_be_mistaken_for_the_verdict_of_record(tmp_path, monkeypatch):
    """`plugin_verdicts` filters on the plain model name, so a `#rep2` row must stay out of it."""
    path, conn = make_db(tmp_path, n=1)
    PR.import_results(conn, {"evalId": "e1", "results": [
        result(False, PR.FAILURE_ASSERT, "directive", prompt=9, completion=2)]}, run_id=1)
    PR.import_results(conn, {"evalId": "e2", "results": [
        result(True, PR.FAILURE_NONE, "clean", prompt=9, completion=2)]}, run_id=1,
        model=phase_b.replicate_model(phase_b.BULK_MODEL, 2))
    conn.commit()
    view = [dict(r) for r in conn.execute("SELECT * FROM plugin_verdicts")]
    assert len(view) == 1 and view[0]["flagged"] == 1, "the replicate must not displace the verdict"
    both = conn.execute("SELECT COUNT(*) FROM grades WHERE grader='plugin'").fetchone()[0]
    assert both == 2


def test_a_replicates_cost_is_priced_by_the_underlying_model(tmp_path):
    """`gpt-5-nano#rep2` is not a model and is not in PRICES; looking it up directly booked
    a $0.79 run as free."""
    path, conn = make_db(tmp_path, n=1)
    got = PR.import_results(conn, {"evalId": "e", "results": [
        result(True, PR.FAILURE_NONE, "clean", prompt=1_000_000, completion=0)]},
        run_id=1, model=phase_b.replicate_model(phase_b.BULK_MODEL, 2))
    assert got["cost_usd"] > 0, "a replicate is not free"
    plain = PR.import_results(conn, {"evalId": "e2", "results": [
        result(True, PR.FAILURE_NONE, "clean", prompt=1_000_000, completion=0)]},
        run_id=1, model=phase_b.BULK_MODEL)
    assert got["cost_usd"] == plain["cost_usd"], "same model, same price"
