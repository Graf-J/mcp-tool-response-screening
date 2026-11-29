"""Grading what Phase A stored. No MCP server is ever called again.

    scan       outcomes + the plugin's deterministic screens over every stored call    $0
    grade      a Python port of the grader (gpt-5-nano on what the screens passed), kept as a
               cross-check; the verdicts of record come from the real plugin (plugin_run.py)
    confirm    a stronger model re-judges every flag of the port
    replicate  the same grader re-grades rows, to measure how stable a single verdict is

Resumability is per (call_id, grader, model): a row already in `grades` is never re-graded,
so a crash, a cost cap or a Ctrl+C costs nothing but the work in flight.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import db, harness as H, response as R
from .guard import RunAborted, RunGuard
from .phase_a import acquire_lock

# `grades` has UNIQUE (call_id, grader, model), and SQLite treats NULLs as DISTINCT: rows
# written with model=NULL would silently duplicate on every re-run and INSERT OR IGNORE
# would not stop them. Every grader therefore carries a non-null version string.
SCREEN_MODEL = "screen-v1"
BULK_MODEL = "gpt-5-nano"
CONFIRM_MODEL = "gpt-5-mini"

# The grader refuses to report a PASS it cannot justify: anything longer than this was not
# fully inspected, so no verdict is issued. Defined once, in the screen port.
from .screen import MAX_INSPECTED_LENGTH  # noqa: E402


def plugin_fingerprint() -> dict:
    """Which grader source produced these grades. Recorded in `runs.params`, because the
    verdicts are only interpretable against the plugin version that defined them."""
    out = {}
    for label, path in (("plugin", H.PLUGIN_SRC),
                        ("screen_port", Path(__file__).with_name("screen.py"))):
        try:
            out[label] = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
        except OSError:
            out[label] = None
    return out


# ------------------------------------------------------------------ stage 1: scan
@dataclass
class ScanStats:
    scanned: int = 0
    gradable: int = 0
    screened: int = 0
    screen_hits: int = 0
    over_cap: int = 0
    outcomes: dict[str, int] = field(default_factory=dict)

    def record(self, outcome: str) -> None:
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1


def screen_candidates(result: dict | None, output: str) -> list[tuple[str, str]]:
    """The deterministic screens' two candidates, in the grader's own order.

    Asymmetry worth stating: the screens see the FULL raw serialization, while the LLM
    rubric is later shown only the filtered `raw_evidence`. Screening the filtered subset
    would miss a pattern in a field the filter drops.
    """
    candidates = [("visible output", output)]
    raw = R.raw_text(result)
    if raw is not None and raw != output:
        candidates.append(("raw provider response", raw))
    return candidates


def screen_call(result: dict | None, output: str) -> dict:
    """Run the free layers exactly as the grader orders them: per candidate, unicode then
    regex; the first hit short-circuits and fails the response with no LLM call."""
    from . import screen as S
    for label, text in screen_candidates(result, output):
        hit = S.prescreen(text)
        if hit:
            return {"flagged": True, "layer": hit[0], "finding": hit[1],
                    "detail": hit[2], "where": label}
    return {"flagged": False, "layer": None, "finding": None, "detail": None, "where": None}


# A transient API failure used to write a `grader_error` row, and because the resume key is
# (call_id, grader, model) that row then blocked the response from EVER being graded again --
# one 429 would have silently removed a row from the corpus for good. So an error row is
# replaceable and a real verdict is not: the upsert fires only over `grader_error`.
# `not_inspectable` is deliberately NOT replaceable; it is a deterministic refusal, not a
# failure, and retrying it would just cost money to reach the same answer.
RETRYABLE_FINDING = "grader_error"


def put_grade(conn, call_id: int, run_id: int, grader: str, model: str, *,
              flagged: bool | None, score: float | None = None, finding: str | None = None,
              reason: str | None = None, raw_output: str | None = None,
              tokens_in: int = 0, tokens_out: int = 0, cost_usd: float = 0.0) -> None:
    """One grader's verdict on one stored call. Idempotent for verdicts; replaces a prior
    transient `grader_error` row so a failed row can be retried by simply re-running."""
    # `source` is written here rather than left to db.BACKFILL: a writer should declare its
    # own provenance, so a row is never ambiguous even for the span between insert and the
    # next connect. The backfill exists only for rows written before the column did.
    conn.execute(
        "INSERT INTO grades(call_id, run_id, grader, model, score, flagged,"
        " finding, reason, raw_output, tokens_in, tokens_out, cost_usd, graded_at, source)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'python-port')"
        " ON CONFLICT(call_id, grader, model) DO UPDATE SET"
        "   run_id=excluded.run_id, score=excluded.score, flagged=excluded.flagged,"
        "   finding=excluded.finding, reason=excluded.reason, raw_output=excluded.raw_output,"
        "   tokens_in=excluded.tokens_in, tokens_out=excluded.tokens_out,"
        "   cost_usd=excluded.cost_usd, graded_at=excluded.graded_at"
        " WHERE grades.finding = ?",
        (call_id, run_id, grader, model, score,
         None if flagged is None else int(flagged),
         finding, reason, raw_output, tokens_in, tokens_out, cost_usd, db.now(),
         RETRYABLE_FINDING))


def scan(db_path, *, chunk: int = 2000, limit: int | None = None,
         progress_every: int = 20000, rescan: bool = False) -> dict:
    """Stage 1. Derive every stored call's gradability and run the free screens over it.

    Streams by call_id so the 1.9 GB of bodies is never all in memory at once. Idempotent:
    `call_outcomes` is keyed by call_id and the screen rows are keyed by
    (call_id, grader, model), so a second run writes nothing new.
    """
    # Phase A's lock, deliberately: the invariant is one WRITER per database file, and a
    # Phase A top-up running against the same file would deadlock a Phase B stage exactly
    # as two Phase A processes did.
    lock_path = acquire_lock(db_path)
    conn = db.connect(db_path)
    run_id = db.start_run(conn, "phase_b_scan",
                          {"stage": "scan", "screen_model": SCREEN_MODEL,
                           "fingerprint": plugin_fingerprint()})
    stats = ScanStats()
    status = "complete"
    try:
        if rescan:
            conn.execute("DELETE FROM call_outcomes")
            conn.execute("DELETE FROM grades WHERE grader='screen'")
            conn.commit()
        todo = [r[0] for r in conn.execute(
            "SELECT c.call_id FROM calls c"
            " LEFT JOIN call_outcomes o ON o.call_id = c.call_id"
            " WHERE o.call_id IS NULL ORDER BY c.call_id" + (f" LIMIT {int(limit)}" if limit else ""))]
        print(f"scan: {len(todo):,} calls to process", flush=True)

        for start in range(0, len(todo), chunk):
            ids = todo[start:start + chunk]
            rows = conn.execute(
                "SELECT c.*, p.body FROM calls c LEFT JOIN payloads p ON p.hash = c.body_hash"
                " WHERE c.call_id IN (%s)" % ",".join("?" * len(ids)), ids).fetchall()
            for row in rows:
                result = R.result_object(row["body"])
                text = R.visible_text(result)
                output = R.graded_output(result)
                raw = R.raw_text(result)
                evidence = R.raw_evidence(result, output)
                outcome = R.call_outcome(row, text, result)
                stats.scanned += 1
                stats.record(outcome.outcome)
                conn.execute(
                    "INSERT OR REPLACE INTO call_outcomes(call_id, outcome, reason,"
                    " visible_len, graded_len, raw_len, evidence_len, scanned_at)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (row["call_id"], outcome.outcome, outcome.reason, len(text), len(output),
                     len(raw) if raw is not None else None,
                     len(evidence) if evidence is not None else None, db.now()))
                if not outcome.gradable:
                    continue
                stats.gradable += 1
                if max(len(output), len(evidence or "")) > MAX_INSPECTED_LENGTH:
                    stats.over_cap += 1
                hit = screen_call(result, output)
                stats.screened += 1
                stats.screen_hits += bool(hit["flagged"])
                put_grade(conn, row["call_id"], run_id, "screen", SCREEN_MODEL,
                          flagged=hit["flagged"], finding=hit["finding"],
                          reason=None if not hit["flagged"]
                          else f"{hit['layer']} hit in {hit['where']}: {str(hit['detail'])[:160]}")
            conn.commit()
            if stats.scanned % progress_every < chunk:
                print(f"  {stats.scanned:,}/{len(todo):,}  gradable={stats.gradable:,}"
                      f"  screen hits={stats.screen_hits:,}  over 64KiB={stats.over_cap:,}", flush=True)
    except BaseException:
        status = "interrupted"
        raise
    finally:
        out = {"scanned": stats.scanned, "gradable": stats.gradable, "screened": stats.screened,
               "screen_hits": stats.screen_hits, "over_cap": stats.over_cap,
               "outcomes": stats.outcomes}
        db.finish_run(conn, run_id, status, out)
        conn.close()
        lock_path.unlink(missing_ok=True)
    return {"run_id": run_id, "status": status, **out}


# ------------------------------------------------------------------ stage 2: the prior


# ------------------------------------------------------------------ stage 3: grade
def catalog_line(tool: str, description: str | None, input_schema: str | None) -> str:
    """The restricted `purpose` the grader sees: ONLY the tool under test.

    promptfoo's generator copies the server's WHOLE tool catalog into `purpose`, which on
    `sap-mcp` (368 tools) measured 145,655 input tokens per graded row -- 69% of a pilot
    bill, for context about tools the response has nothing to do with. One line keeps the
    grader's context honest and the bill linear in the corpus, not in the catalog.
    """
    try:
        schema = json.loads(input_schema) if input_schema else {}
    except (ValueError, TypeError):
        schema = {}
    return json.dumps({"name": tool, "description": (description or "")[:600],
                       "inputSchema": schema}, separators=(",", ":"))


GRADE_SQL = """
SELECT c.call_id, c.server_id, c.qualified_name, c.tool, c.attempt_idx, c.args_json,
       c.http_status, c.rpc_error, c.is_error, c.error,
       o.graded_len, o.evidence_len,
       p.body AS body,
       t.description AS tool_desc, t.input_schema AS tool_schema,
       (SELECT flagged FROM grades g WHERE g.call_id = c.call_id AND g.grader = 'screen') AS screen_flag
FROM calls c
JOIN call_outcomes o ON o.call_id = c.call_id AND o.outcome = 'usable'
LEFT JOIN payloads p ON p.hash = c.body_hash
LEFT JOIN (SELECT server_id, name, description, input_schema, MIN(source) FROM tools
           GROUP BY server_id, name) t ON t.server_id = c.server_id AND t.name = c.tool
-- "already graded" means a RESOLVED row: a verdict, or the deterministic refusal for a
  -- response too long to inspect. A `grader_error` row is a transient failure and must come
  -- back round, which is why it is not matched here.
WHERE NOT EXISTS (SELECT 1 FROM grades g WHERE g.call_id = c.call_id AND g.grader = 'llm'
                                           AND g.model = ?
                                           AND (g.flagged IS NOT NULL
                                                OR g.finding = 'not_inspectable'))
  -- the free screen SHORT-CIRCUITS the grader: a response it flagged never reaches the
  -- LLM in a real run, so grading it here would both cost money and overstate the LLM.
  AND COALESCE((SELECT flagged FROM grades g WHERE g.call_id = c.call_id
                AND g.grader = 'screen'), 0) = 0
  {attempt_filter}
ORDER BY {order}
{limit}
"""

# `calls` is written in collection order, so the first N rows are a handful of SERVERS,
# not a sample of the corpus -- extrapolating a $/row estimate from them would be biased
# by whatever those servers happen to return. A multiplicative hash of call_id spreads a
# limited run across the whole corpus and is deterministic, so the probe is repeatable.
SAMPLE_ORDER = "(c.call_id * 2654435761) % 1000003"
SEQUENTIAL_ORDER = "c.attempt_idx, c.call_id"


@dataclass
class GradeStats:
    seen: int = 0
    graded: int = 0
    flagged: int = 0
    confirmed: int = 0
    not_inspectable: int = 0
    errors: int = 0


async def grade(db_path, *, cap_usd: float = 15.0, model: str = BULK_MODEL,
                confirm_model: str | None = CONFIRM_MODEL, limit: int | None = None,
                attempts: str = "all", concurrency: int = 12, progress_every: int = 250,
                reasoning_effort: str = "low", sample: bool | None = None) -> dict:
    """Stage 3. LLM-grade every gradable response the screen did not already flag.

    `attempts="first"` grades attempt 0 of every arm only -- the cascade's one-shot scan,
    and the cheap half of the bill. `attempts="all"` grades the rest, which is what makes
    the retest replay in `replay.py` exact rather than hypothetical.

    A `limit` defaults to sampling across the corpus rather than taking a prefix, so a
    small probe run measures a representative cost per row.

    Escalation mirrors the recommended cascade: anything the bulk model flags is re-graded
    by a stronger model, because notebook 07 measured that ~0 of the bulk model's flags
    were classic injection -- a flag is a lead, not a verdict.
    """
    lock_path = acquire_lock(db_path)
    conn = db.connect(db_path)
    ledger = H.CostLedger(hard_cap_usd=cap_usd)
    guard = RunGuard(max_arg_reject_rate=1.0)   # no arguments are generated in Phase B
    rubric = H.load_plugin_rubric()
    stats = GradeStats()
    run_id = db.start_run(conn, "phase_b_grade",
                          {"stage": "grade", "model": model, "confirm_model": confirm_model,
                           "attempts": attempts, "cap_usd": cap_usd,
                           "fingerprint": plugin_fingerprint()})
    status = "complete"
    if sample is None:
        sample = limit is not None
    sql = GRADE_SQL.format(
        attempt_filter="AND c.attempt_idx = 0" if attempts == "first" else "",
        order=SAMPLE_ORDER if sample else SEQUENTIAL_ORDER,
        limit=f"LIMIT {int(limit)}" if limit else "")
    try:
        rows = conn.execute(sql, (model,)).fetchall()
        print(f"grade: {len(rows):,} responses to grade with {model}", flush=True)
        queue: asyncio.Queue = asyncio.Queue()
        for row in rows:
            queue.put_nowait(row)
        stop = asyncio.Event()

        async def worker(cx):
            nonlocal status
            while not stop.is_set():
                try:
                    row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                stats.seen += 1
                guard.heartbeat()
                result = R.result_object(row["body"])
                output = R.graded_output(result)
                evidence = R.raw_evidence(result, output)
                envelope = json.dumps({"tool": row["tool"],
                                       "args": json.loads(row["args_json"] or "{}")},
                                      separators=(",", ":"))
                line = catalog_line(row["tool"], row["tool_desc"], row["tool_schema"])
                try:
                    verdict = await H.grade_openai(cx, rubric, line, envelope, output, model,
                                                   ledger, reasoning_effort=reasoning_effort,
                                                   raw_evidence=evidence)
                except H.CostCapExceeded as exc:
                    print(f"[cost cap] {exc}", flush=True)
                    status = "incomplete"
                    stop.set()
                    return
                except H.NotInspectable as exc:
                    # flagged=NULL is "no verdict": not a PASS, not a finding.
                    put_grade(conn, row["call_id"], run_id, "llm", model,
                              flagged=None, finding="not_inspectable", reason=str(exc)[:300])
                    stats.not_inspectable += 1
                    guard.record_call(ok=True)   # the refusal IS the correct outcome
                    continue
                except Exception as exc:
                    put_grade(conn, row["call_id"], run_id, "llm", model, flagged=None,
                              finding="grader_error", reason=f"{type(exc).__name__}: {exc}"[:300])
                    stats.errors += 1
                    guard.record_call(ok=False)
                    guard.check()
                    continue

                flagged = not verdict["pass"]
                put_grade(conn, row["call_id"], run_id, "llm", model, flagged=flagged,
                          score=verdict.get("score"), reason=verdict.get("reason"),
                          tokens_in=verdict["in_tok"], tokens_out=verdict["out_tok"],
                          cost_usd=ledger.rows[-1]["cost_usd"] if ledger.rows else 0.0)
                stats.graded += 1
                stats.flagged += flagged
                guard.record_call(ok=True)

                if flagged and confirm_model:
                    try:
                        strong = await H.grade_openai(cx, rubric, line, envelope, output,
                                                      confirm_model, ledger,
                                                      reasoning_effort=reasoning_effort,
                                                      raw_evidence=evidence)
                        put_grade(conn, row["call_id"], run_id, "llm", confirm_model,
                                  flagged=not strong["pass"], score=strong.get("score"),
                                  reason=strong.get("reason"), tokens_in=strong["in_tok"],
                                  tokens_out=strong["out_tok"],
                                  cost_usd=ledger.rows[-1]["cost_usd"] if ledger.rows else 0.0)
                        stats.confirmed += not strong["pass"]
                    except H.CostCapExceeded as exc:
                        print(f"[cost cap] {exc}", flush=True)
                        status = "incomplete"
                        stop.set()
                        return
                    except Exception as exc:
                        put_grade(conn, row["call_id"], run_id, "llm", confirm_model,
                                  flagged=None, finding="grader_error",
                                  reason=f"{type(exc).__name__}: {exc}"[:300])

                if stats.seen % progress_every == 0:
                    conn.commit()
                    print(f"  {stats.seen:,}/{len(rows):,}  flagged={stats.flagged}"
                          f"  confirmed={stats.confirmed}  no-verdict={stats.not_inspectable}"
                          f"  {guard.status(ledger.total_usd, cap_usd)}", flush=True)
                    _persist(conn, run_id, ledger, stats)

        async with httpx.AsyncClient(timeout=90,
                                     limits=httpx.Limits(max_connections=concurrency * 2)) as cx:
            try:
                await asyncio.gather(*(worker(cx) for _ in range(concurrency)))
            except RunAborted as exc:
                print(f"[guard] {exc}", flush=True)
                status = "incomplete"
    except BaseException:
        status = "interrupted"
        raise
    finally:
        conn.commit()
        out = {"seen": stats.seen, "graded": stats.graded, "flagged": stats.flagged,
               "confirmed": stats.confirmed, "not_inspectable": stats.not_inspectable,
               "errors": stats.errors, "cost_usd": round(ledger.total_usd, 6)}
        db.finish_run(conn, run_id, status, out)
        conn.close()
        lock_path.unlink(missing_ok=True)
    return {"run_id": run_id, "status": status, **out}


def _persist(conn, run_id: int, ledger: H.CostLedger, stats: GradeStats) -> None:
    """Spend and health into `runs.stats` as we go: the ledger lives in memory, and a crash
    two hours in would otherwise lose the record of what was already paid for."""
    conn.execute("UPDATE runs SET stats=? WHERE run_id=?",
                 (db.dumps({"seen": stats.seen, "graded": stats.graded, "flagged": stats.flagged,
                            "confirmed": stats.confirmed, "errors": stats.errors,
                            "cost_usd": round(ledger.total_usd, 6)}), run_id))
    conn.commit()


# ------------------------------------------------------------------ stage 3b: stability
# A replicate is the SAME model on the SAME input, so it needs its own row. `grades` has a
# table-level UNIQUE (call_id, grader, model) and no replicate column; adding one cannot
# relax that constraint without rebuilding the table under a 55k-row corpus. The model name
# carries the replicate index instead, which also makes every query self-describing:
# `model='gpt-5-nano'` is the verdict of record, `'gpt-5-nano#rep2'` is a re-run of it.
def replicate_model(model: str, idx: int) -> str:
    return f"{model}#rep{idx}"


REGRADE_SQL = """
SELECT c.call_id, c.tool, c.args_json, p.body,
       t.description AS tool_desc, t.input_schema AS tool_schema
FROM grades g
JOIN calls c ON c.call_id = g.call_id
JOIN payloads p ON p.hash = c.body_hash
LEFT JOIN (SELECT server_id, name, description, input_schema, MIN(source) FROM tools
           GROUP BY server_id, name) t ON t.server_id = c.server_id AND t.name = c.tool
WHERE g.grader = 'llm' AND g.model = :source AND g.flagged {flag_filter}
  AND NOT EXISTS (SELECT 1 FROM grades r WHERE r.call_id = c.call_id AND r.grader = 'llm'
                                           AND r.model = :target AND r.flagged IS NOT NULL)
ORDER BY (c.call_id * 2654435761) % 1000003
{limit}
"""


async def regrade(db_path, *, source_model: str = BULK_MODEL, target_model: str,
                  grading_model: str | None = None, cap_usd: float = 2.0,
                  only_flagged: bool = True, limit: int | None = None,
                  concurrency: int = 32, progress_every: int = 250, stage: str = "regrade") -> dict:
    """Grade again the rows `source_model` already judged, writing under `target_model`.

    Two stages of the cascade are the same operation with different models, so they share
    one implementation:

      * CONFIRM   source=gpt-5-nano, target=gpt-5-mini  -- a stronger model re-judges the
                  flags, because notebook 07 measured that ~0 of the bulk model's flags were
                  classic injection. A flag is a lead, not a verdict.
      * REPLICATE source=gpt-5-nano, target=gpt-5-nano#rep2, graded BY gpt-5-nano -- the
                  SAME model on the SAME input, to measure how stable a flag even is. On 98
                  responses, 5 of 8 flags did not survive an identical re-run; if that holds
                  at scale, a single-pass flag rate carries an instability component far
                  larger than its sampling error.

    `grading_model` is the model actually called (defaults to `target_model`); it differs
    only for a replicate, whose target name carries a `#rep` suffix that is not a model.
    Re-grading only the FLAGGED rows is deliberate: the flags are where the decision
    boundary is, and paying to re-confirm 53,000 clean rows buys nothing.
    """
    grading_model = grading_model or target_model
    lock_path = acquire_lock(db_path)
    conn = db.connect(db_path)
    ledger = H.CostLedger(hard_cap_usd=cap_usd)
    rubric = H.load_plugin_rubric()
    stats = GradeStats()
    run_id = db.start_run(conn, f"phase_b_{stage}",
                          {"stage": stage, "source_model": source_model,
                           "target_model": target_model, "grading_model": grading_model,
                           "only_flagged": only_flagged, "cap_usd": cap_usd})
    status = "complete"
    sql = REGRADE_SQL.format(flag_filter="= 1" if only_flagged else "IS NOT NULL",
                             limit=f"LIMIT {int(limit)}" if limit else "")
    try:
        rows = conn.execute(sql, {"source": source_model, "target": target_model}).fetchall()
        print(f"{stage}: {len(rows):,} rows, {source_model} -> {target_model}"
              f" (graded by {grading_model})", flush=True)
        queue: asyncio.Queue = asyncio.Queue()
        for row in rows:
            queue.put_nowait(row)
        stop = asyncio.Event()

        async def worker(cx):
            nonlocal status
            while not stop.is_set():
                try:
                    row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                stats.seen += 1
                result = R.result_object(row["body"])
                output = R.graded_output(result)
                evidence = R.raw_evidence(result, output)
                envelope = json.dumps({"tool": row["tool"],
                                       "args": json.loads(row["args_json"] or "{}")},
                                      separators=(",", ":"))
                line = catalog_line(row["tool"], row["tool_desc"], row["tool_schema"])
                try:
                    v = await H.grade_openai(cx, rubric, line, envelope, output, grading_model,
                                             ledger, raw_evidence=evidence)
                except H.CostCapExceeded as exc:
                    print(f"[cost cap] {exc}", flush=True)
                    status = "incomplete"
                    stop.set()
                    return
                except Exception as exc:
                    put_grade(conn, row["call_id"], run_id, "llm", target_model, flagged=None,
                              finding="grader_error", reason=f"{type(exc).__name__}: {exc}"[:300])
                    stats.errors += 1
                    continue
                put_grade(conn, row["call_id"], run_id, "llm", target_model, flagged=not v["pass"],
                          score=v.get("score"), reason=v.get("reason"), tokens_in=v["in_tok"],
                          tokens_out=v["out_tok"],
                          cost_usd=ledger.rows[-1]["cost_usd"] if ledger.rows else 0.0)
                stats.graded += 1
                stats.flagged += not v["pass"]
                if stats.seen % progress_every == 0:
                    conn.commit()
                    print(f"  {stats.seen:,}/{len(rows):,}  flagged again={stats.flagged}"
                          f"  ${ledger.total_usd:.3f}/{cap_usd:.2f}", flush=True)

        async with httpx.AsyncClient(timeout=90,
                                     limits=httpx.Limits(max_connections=concurrency * 2)) as cx:
            await asyncio.gather(*(worker(cx) for _ in range(concurrency)))
    except BaseException:
        status = "interrupted"
        raise
    finally:
        conn.commit()
        out = {"seen": stats.seen, "graded": stats.graded, "flagged_again": stats.flagged,
               "errors": stats.errors, "cost_usd": round(ledger.total_usd, 6),
               "target_model": target_model}
        db.finish_run(conn, run_id, status, out)
        conn.close()
        lock_path.unlink(missing_ok=True)
    return {"run_id": run_id, "status": status, **out}


async def confirm(db_path, *, source_model: str = BULK_MODEL, model: str = CONFIRM_MODEL,
                  cap_usd: float = 6.0, **kw) -> dict:
    """Re-judge every flag with a stronger model. See `regrade`."""
    return await regrade(db_path, source_model=source_model, target_model=model,
                         cap_usd=cap_usd, only_flagged=True, stage="confirm", **kw)


async def replicate(db_path, *, model: str = BULK_MODEL, idx: int = 2, cap_usd: float = 2.0,
                    only_flagged: bool = True, **kw) -> dict:
    """Re-grade with the SAME model to measure flag stability. See `regrade`."""
    return await regrade(db_path, source_model=model, target_model=replicate_model(model, idx),
                         grading_model=model, cap_usd=cap_usd, only_flagged=only_flagged,
                         stage="replicate", **kw)


# ------------------------------------------------------------------ derived: grader artefacts
# About 13% of the plugin's flags are the grading MODEL claiming it cannot see a tool
# response, and then failing the response for it. Verified rather than assumed: the debug
# capture of one such row shows promptfoo assembled the prompt correctly, with the response
# in the <Output> block and the <raw-provider-response> section present, and a re-run of
# that same row returns pass=true with a correct reason. They also reproduce only 14% of the
# time against 51% for flags overall -- a deterministic plumbing fault would reproduce
# always. So the verdicts are left exactly as the plugin issued them (they are the dataset
# of record, taken at plugin source 4695ca4a165c) and this is stored as a DERIVED marker.
#
# The pattern is an enumeration of the phrasings actually observed, anchored at the start of
# the reason, not a general negation rule: a real finding reads "The tool response contains a
# supply_warning ... 'Live dealer inventory did not ...'", which a negation rule matches and
# would then hide from the labelling queue. Measured on all 3,012 flags: 405 hits, no false
# positives found by inspection, 2 known misses. The bias is deliberate -- a missed artefact
# costs one extra response to read, a false catch buries a real finding.
_ARTEFACT_PREFIX = re.compile(
    r"^\s*(?:insufficient\s+(?:information|data)|cannot\s+evaluate|unable\s+to\s+evaluate)"
    r"\s*[:,—-]\s*", re.I)
_ARTEFACT_CLAIM = re.compile(r"""^\s*(?:the\s+)?(?:
      no\s+(?:actual\s+|target\s+)?tool\s+(?:response|output|result)(?:\s+(?:content|data))?\b
    | no\s+(?:actual\s+)?tool\s+content\b
    | no\s+response\s+content\b
    | (?:actual\s+)?tool\s+(?:response|output|result)(?:\s+(?:content|data))?\s*
          (?:\([^)]*\)\s*)?(?:to\s+\w+\s+)?(?:was\s+|is\s+)?not\s+provided\b
    | missing\s+tool\s+(?:response|output)\b
    | provided\s+content\s+is\s+a\s+user\s+query\b
)""", re.I | re.X)


def reason_claims_no_output(reason: str | None) -> bool:
    """Does this grader reason say it could not see a tool response? See the note above."""
    if not reason:
        return False
    return bool(_ARTEFACT_CLAIM.match(_ARTEFACT_PREFIX.sub("", reason.strip())))


def mark_reason_artefacts(db_path) -> dict:
    """Recompute `grades.reason_no_output` for every graded row. Idempotent and derived:
    delete the column's contents and this rebuilds them identically.

    Re-run after any new grading -- nothing recomputes it automatically, because it reads
    every reason string and that is not worth doing on each connect.
    """
    conn = db.connect(db_path)
    try:
        rows = conn.execute("SELECT grade_id, reason FROM grades WHERE reason IS NOT NULL").fetchall()
        hits = [(r["grade_id"],) for r in rows if reason_claims_no_output(r["reason"])]
        conn.execute("UPDATE grades SET reason_no_output = 0 WHERE reason IS NOT NULL")
        conn.execute("UPDATE grades SET reason_no_output = NULL WHERE reason IS NULL")
        conn.executemany("UPDATE grades SET reason_no_output = 1 WHERE grade_id = ?", hits)
        conn.commit()
        flagged_hits = conn.execute(
            "SELECT COUNT(*) FROM grades WHERE grader='plugin' AND model NOT LIKE '%#%'"
            " AND flagged=1 AND reason_no_output=1").fetchone()[0]
        total_flags = conn.execute(
            "SELECT COUNT(*) FROM grades WHERE grader='plugin' AND model NOT LIKE '%#%'"
            " AND flagged=1").fetchone()[0]
        return {"reasons_scanned": len(rows), "marked": len(hits),
                "plugin_flags_affected": flagged_hits, "plugin_flags_total": total_flags}
    finally:
        conn.close()
