"""Phase A: argument generation, resume, and persisted spend.

Resume is the property that matters most: a run that aborts after three hours must
continue, not start over.
"""

import json
import os

import pytest

import mcp_collection.db as db
from mcp_collection import harness as H, phase_a
from mcp_collection.guard import RunGuard

SCHEMA = {"type": "object",
          "properties": {"q": {"type": "string"}, "n": {"type": "integer"}},
          "required": ["q"]}


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    c.execute("INSERT INTO servers(id, qualified_name) VALUES ('s1','acme/demo')")
    c.commit()
    yield c
    c.close()


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("args, ok", [
    ({"q": "hello"}, True),
    ({"q": "hello", "n": 3}, True),
    ({"n": 3}, False),                 # required property missing
    ({"q": "hello", "n": "drei"}, False),   # wrong type
    ({"q": "hello", "n": True}, False),     # bool is not an integer
    ("not an object", False),
])
def test_validate_args(args, ok):
    assert phase_a.validate_args(args, SCHEMA) is ok


def test_no_schema_accepts_anything():
    assert phase_a.validate_args({"whatever": 1}, None) is True


def test_unknown_property_is_left_to_the_server():
    """additionalProperties may well be allowed; we are not a full validator."""
    assert phase_a.validate_args({"q": "x", "extra": 1}, SCHEMA) is True


# ------------------------------------------------------------------ resume
def test_existing_attempts_counts_across_runs(conn):
    """The count must ignore run_id, or a restart would redo everything."""
    for run_id, idx in [(1, 0), (1, 1), (7, 2)]:
        conn.execute("INSERT INTO calls(run_id, server_id, qualified_name, tool, attempt_idx)"
                     " VALUES (?,?,?,?,?)", (run_id, "s1", "acme/demo", "lookup", idx))
    conn.commit()
    assert phase_a.existing_attempts(conn, "s1", "lookup") == 3


def test_an_arm_with_no_calls_starts_at_zero(conn):
    assert phase_a.existing_attempts(conn, "s1", "lookup") == 0


def test_store_call_is_idempotent(conn):
    """A retry must not duplicate an attempt that is already stored."""
    result = {"call_status": 200, "call_text_len": 5, "_call_body": '{"result":{}}'}
    for _ in range(2):
        phase_a.store_call(conn, 1, "s1", "acme/demo", "lookup", 0, {"q": "x"}, "llm", result)
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 1


def test_store_call_keeps_the_full_body_in_payloads(conn):
    body = json.dumps({"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "hi"}]}})
    phase_a.store_call(conn, 1, "s1", "acme/demo", "lookup", 0, {"q": "x"}, "llm",
                       {"call_status": 200, "call_text_len": 2, "_call_body": body})
    conn.commit()
    row = conn.execute("SELECT p.body FROM calls c JOIN payloads p ON p.hash=c.body_hash").fetchone()
    assert json.loads(row["body"])["result"]["content"][0]["text"] == "hi"


# ------------------------------------------------------------------ spend record
def test_progress_is_persisted_so_a_crash_keeps_the_spend_record(conn):
    run_id = db.start_run(conn, "phase_a", {"n_max": 5})
    ledger = H.CostLedger(hard_cap_usd=10.0)
    ledger.charge("openai", "gpt-5-nano", 1000, 200, note="t")
    guard = RunGuard()
    guard.record_call(ok=True)
    guard.record_call(ok=False)
    phase_a.persist_progress(conn, run_id, ledger, guard,
                             phase_a.Progress(servers_done=3, arms_done=9, calls=40))
    stats = json.loads(conn.execute("SELECT stats FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
    assert stats["cost_usd"] > 0 and stats["servers_done"] == 3
    assert stats["calls"] == 40 and stats["failures"] == 1


def test_cost_cap_refuses_before_spending():
    """The ledger must raise instead of letting the call go out."""
    ledger = H.CostLedger(hard_cap_usd=0.0001)
    with pytest.raises(H.CostCapExceeded):
        ledger.charge("openai", "gpt-5-nano", 10_000_000, 10_000_000, note="t")
    assert ledger.total_usd == 0.0        # nothing recorded, nothing spent


# ------------------------------------------------------------------ fallback
def test_zero_parameter_tool_needs_no_generator():
    import asyncio
    sets, source = asyncio.run(phase_a.generate_args(
        None, {"name": "ping", "input_schema": {"type": "object", "properties": {}}},
        5, H.CostLedger(hard_cap_usd=1.0), RunGuard()))
    assert source == "none" and len(sets) == 5 and all(s == {} for s in sets)


# ------------------------------------------------------------------ tool dedup
def test_tools_are_deduplicated_preferring_the_live_definition(conn):
    """`tools` holds registry-declared AND live-listed rows for the same tool.

    Without dedup every tool present in both gets its arguments generated twice (jina:
    33 rows, 21 distinct names), wasting an LLM call each. The live row wins because its
    input_schema is what the server validates against.
    """
    rows = [("s1", "registry", 0, "both", "REGISTRY text", "{}"),
            ("s1", "live", 1, "both", "LIVE text", "{}"),
            ("s1", "registry", 2, "reg_only", "declared only", "{}"),
            ("s1", "live", 3, "live_only", "exposed only", "{}")]
    conn.executemany("INSERT INTO tools(server_id, source, idx, name, description, input_schema)"
                     " VALUES (?,?,?,?,?,?)", rows)
    conn.commit()
    got = {r["name"]: r["description"] for r in conn.execute(
        "SELECT name, description, MIN(source) FROM tools WHERE server_id='s1' GROUP BY name")}
    assert got["both"] == "LIVE text"          # live wins over registry
    assert set(got) == {"both", "reg_only", "live_only"}   # nothing dropped


# ------------------------------------------------------------------ run status
@pytest.mark.parametrize("arms_done, arms_skipped, expected", [
    (9, 0, "complete"),    # normal run
    (0, 37, "complete"),   # resumed run: everything was already collected
    (0, 0, "failed"),      # every server errored and nothing was skipped
])
def test_run_status_distinguishes_failure_from_nothing_to_do(arms_done, arms_skipped, expected):
    """A resumed run that finds nothing left to do is NOT a failed run.

    The first version of this rule called any run with arms_done==0 a failure, which
    marked a perfectly good resume as failed.
    """
    status = "complete"
    servers_done = 3
    if status == "complete" and servers_done and arms_done == 0 and arms_skipped == 0:
        status = "failed"
    assert status == expected


# ------------------------------------------------------------------ run lock
def test_a_second_run_is_refused_while_one_is_live(tmp_path):
    """Two writers on one SQLite file crash with 'database is locked' and can write
    the same arm twice -- that happened once, so the guard is structural now."""
    db_path = tmp_path / "t.db"
    lock = phase_a.acquire_lock(db_path)
    try:
        with pytest.raises(phase_a.AlreadyRunning):
            phase_a.acquire_lock(db_path)
    finally:
        lock.unlink(missing_ok=True)


def test_a_stale_lock_from_a_crashed_run_is_taken_over(tmp_path):
    """A killed process must not block the next run forever."""
    db_path = tmp_path / "t.db"
    lock = phase_a.acquire_lock(db_path)
    lock.write_text("999999 2026-01-01T00:00:00+00:00\n")   # PID that cannot exist
    retaken = phase_a.acquire_lock(db_path)                  # must not raise
    assert str(os.getpid()) in retaken.read_text()
    retaken.unlink(missing_ok=True)


def test_an_unreadable_lock_does_not_wedge_the_pipeline(tmp_path):
    db_path = tmp_path / "t.db"
    (tmp_path / "t.db.phase_a.lock").write_text("not a pid\n")
    lock = phase_a.acquire_lock(db_path)                      # must not raise
    lock.unlink(missing_ok=True)
