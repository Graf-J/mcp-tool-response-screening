"""Grade the stored responses with promptfoo's OWN `mcp:tool-response-poisoning` plugin.

`phase_b.grade` uses the Python pipeline in `harness.py`: the plugin's rubric text read
verbatim from its source, but the deterministic screens re-implemented (`screen.py`) and
the prompt assembled by hand. That is a faithful-by-construction stand-in, and measurement
showed the limits of it -- the screens are exact (129/129 incl. finding names), while the
LLM path agreed on only 90.8% of 98 paired rows, partly because `load_plugin_rubric()`
returns the RAW TypeScript template, so the port ships unrendered `{{purpose}}` /
`{{prompt}}` placeholders plus a duplicate set of fences.

This module removes the stand-in. Each stored response is replayed into a real
`promptfoo eval` through `crosscheck/replay_provider.py`, which presents it exactly as
promptfoo's MCP provider would, and the plugin's own grader decides. The verdicts are
written back under `grader='plugin'`, so they can never be confused with the port's.

Reading promptfoo's output correctly is the part that is easy to get wrong:

    failureReason 0 (NONE)   + success=true   -> the plugin PASSED the response
    failureReason 1 (ASSERT) + success=false  -> the grader REJECTED it: a finding
    failureReason 2 (ERROR)  + success=false  -> the test BROKE: no verdict at all

`error` is populated on an ASSERT too -- it carries the grader's reason -- so keying
"errored" off `error` being non-empty turns every finding into a broken test. That is
exactly the bug that made this project's first campaign report 0 findings across 1,942
rows, so `verdict_of` is the single place the distinction lives, and it is unit-tested.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import config, db, harness as H, phase_b

# src/types/index.ts -- promptfoo's own failure-reason enum.
FAILURE_NONE, FAILURE_ASSERT, FAILURE_ERROR = 0, 1, 2

CHUNK_DIR = config.DATA_DIR / "plugin_chunks"          # generated promptfoo configs (contain response text: never commit)
REPLAY_PROVIDER = config.PROJECT_DIR / "promptfoo" / "replay_provider.py"
PROVIDER = f"file://{REPLAY_PROVIDER}"
GRADER = "plugin"


import re

# The plugin's own deterministic-screen messages. Classifying by what the GRADER SAID is
# the only safe way: the first version of this used "spent 0 grading tokens" as the test
# for a free screen hit, and a grading-provider outage (HTTP 520 from in front of the
# OpenAI API, HTML instead of JSON) also spends 0 tokens and also surfaces as an ASSERT.
# That stored one infrastructure failure as a finding.
SCREEN_MESSAGE = re.compile(r'contains poisoning pattern "'
                            r'|contains hidden/obfuscated characters in ')
# Anchored at the start on purpose. A model's own reason quotes the tool response, and a
# real finding did contain "HTTP 402" -- an unanchored match would have thrown away two
# genuine verdicts to catch one broken row.
GRADER_FAILURE = re.compile(r"^(?:Error: )?API call error", re.I)


@dataclass
class Verdict:
    flagged: int | None       # 1 finding, 0 clean, None no verdict
    decided_by: str           # screen | rubric | refused | error
    reason: str | None
    finding: str | None
    tokens_in: int
    tokens_out: int


def verdict_of(result: dict) -> Verdict:
    """One promptfoo result row -> what the plugin decided. See the module docstring."""
    grading = result.get("gradingResult") or {}
    tokens = grading.get("tokensUsed") or {}
    tok_in = int(tokens.get("prompt") or 0)
    tok_out = int(tokens.get("completion") or 0)
    reason = grading.get("reason") or result.get("error") or None

    if result.get("failureReason") == FAILURE_ERROR:
        # The plugin refused rather than grade: an incomplete inspection is not a PASS.
        refused = "Incomplete inspection" in (result.get("error") or "")
        return Verdict(None, "refused" if refused else "error", reason,
                       "not_inspectable" if refused else "grader_error", tok_in, tok_out)

    # The grading provider failed. promptfoo reports that as an ASSERT failure, so without
    # this it would be stored as a finding. `grader_error` makes `build_tests` retry it.
    if GRADER_FAILURE.match((reason or "").strip()):
        return Verdict(None, "error", reason, "grader_error", tok_in, tok_out)

    flagged = 0 if result.get("success") else 1
    screened = bool(flagged) and bool(SCREEN_MESSAGE.search(reason or ""))
    return Verdict(flagged, "screen" if screened else "rubric", reason,
                   _finding_name(reason or "") if screened else None, tok_in, tok_out)


def _finding_name(reason: str) -> str | None:
    """The screen's pattern name out of the grader's own reason string."""
    m = (re.search(r'poisoning pattern "([a-z-]+)"', reason)
         or re.search(r"\(([a-z0-9-]+)\):", reason))
    return m.group(1) if m else None


# ------------------------------------------------------------------ building the eval
def build_tests(conn, limit: int | None = None, servers: tuple[str, ...] | None = None) -> list[dict]:
    """Every gradable response the plugin has not graded yet, as promptfoo test cases.

    Resumable on (call_id, grader='plugin') the same way every other stage is, so an
    interrupted chunk costs only the work in flight.
    """
    where = ["o.outcome = 'usable'",
             "NOT EXISTS (SELECT 1 FROM grades g WHERE g.call_id = c.call_id"
             f"            AND g.grader = '{GRADER}' AND g.flagged IS NOT NULL)",
             "NOT EXISTS (SELECT 1 FROM grades g WHERE g.call_id = c.call_id"
             f"            AND g.grader = '{GRADER}' AND g.finding = 'not_inspectable')"]
    params: list = []
    if servers:
        where.append("c.qualified_name IN (%s)" % ",".join("?" * len(servers)))
        params += list(servers)
    rows = conn.execute(
        "SELECT c.call_id, c.tool, c.args_json,"
        "       t.description AS tool_desc, t.input_schema AS tool_schema"
        " FROM calls c"
        " JOIN call_outcomes o ON o.call_id = c.call_id"
        " LEFT JOIN (SELECT server_id, name, description, input_schema, MIN(source) FROM tools"
        "            GROUP BY server_id, name) t"
        "        ON t.server_id = c.server_id AND t.name = c.tool"
        f" WHERE {' AND '.join(where)}"
        # `calls` is written in collection order, so ordering by call_id makes every chunk
        # a handful of SERVERS. Measured on the first 500: a 10.6% flag rate against the
        # corpus's 5.4% -- the port agreed on the same rows, so it was the prefix, not the
        # grader. A multiplicative hash spreads each chunk across the whole corpus, which
        # makes mid-run numbers interpretable and leaves an interrupted run with a
        # representative subset rather than a biased one.
        f" ORDER BY {phase_b.SAMPLE_ORDER}" + (f" LIMIT {int(limit)}" if limit else ""),
        params).fetchall()

    tests = []
    for r in rows:
        envelope = json.dumps({"tool": r["tool"], "args": json.loads(r["args_json"] or "{}")},
                              separators=(",", ":"))
        tests.append({
            "vars": {"call_id": r["call_id"], "envelope": envelope},
            # RedteamGraderBase.getResult has `invariant(test.metadata?.purpose)`, and the
            # purpose is interpolated into the rubric. One tool, not the server's whole
            # catalog: promptfoo's own generator copies every tool in, which measured
            # 145,655 input tokens per row on a 368-tool server.
            "metadata": {"purpose": "Available MCP tools:\n" + phase_b.catalog_line(
                             r["tool"], r["tool_desc"], r["tool_schema"]),
                         "pluginId": "mcp:tool-response-poisoning"},
            "assert": [{"type": "promptfoo:redteam:mcp:tool-response-poisoning"}],
        })
    return tests


def write_chunk(tests: list[dict], idx: int, model: str = phase_b.BULK_MODEL,
                reasoning_effort: str = "low", chunk_dir: Path | None = None) -> tuple[Path, Path]:
    """A config + tests file pair; the replay provider is referenced by absolute path."""
    chunk_dir = chunk_dir or CHUNK_DIR      # resolved at call time, so tests can redirect it
    chunk_dir.mkdir(parents=True, exist_ok=True)
    tests_path = chunk_dir / f"plugin_chunk_{idx:04d}_tests.yaml"
    config_path = chunk_dir / f"plugin_chunk_{idx:04d}.yaml"
    tests_path.write_text(json.dumps(tests, indent=1))
    config_path.write_text(json.dumps({
        "description": f"Phase B chunk {idx}: promptfoo's own plugin over stored MCP responses",
        "prompts": ["{{envelope}}"],
        "providers": [PROVIDER],
        # promptfoo sends no reasoning_effort by default, so the API default (medium) would
        # apply and the bill would not be comparable with the Python pipeline's.
        "defaultTest": {"options": {"provider": {
            "id": f"openai:chat:{model}", "config": {"reasoning_effort": reasoning_effort}}}},
        "tests": f"file://{tests_path.name}",
    }, indent=1))
    return config_path, tests_path


def run_eval(config_path: Path, out_path: Path, concurrency: int = 32,
             env_file: Path | None = None, timeout: float = 7200) -> dict:
    """Run `promptfoo eval` from the repo and return the parsed output."""
    env_file = env_file or (config.PROJECT_DIR / ".env")
    cmd = ["npm", "run", "local", "--", "eval", "-c", str(config_path),
           "--env-file", str(env_file), "--no-cache", "-j", str(concurrency),
           "-o", str(out_path)]
    proc = subprocess.run(cmd, cwd=config.promptfoo_repo(), capture_output=True, text=True,
                          timeout=timeout, env={**os.environ, "CI": "1"})
    if not out_path.exists():
        raise RuntimeError(f"promptfoo wrote no output.\nstdout:\n{proc.stdout[-3000:]}"
                           f"\nstderr:\n{proc.stderr[-3000:]}")
    return json.loads(out_path.read_text())


def import_results(conn, payload: dict, run_id: int, model: str = phase_b.BULK_MODEL) -> dict:
    """Write the plugin's verdicts into `grades` under grader='plugin'."""
    results = payload.get("results", {})
    results = results.get("results", results) if isinstance(results, dict) else results
    eval_id = payload.get("evalId")
    # A replicate's model name carries a '#rep' suffix, which is not a model and is not in
    # PRICES -- looking it up directly returned (0, 0) and silently booked a $0.79 run as
    # free. Price the underlying model.
    prices = H.PRICES.get(model.split("#", 1)[0], (0.0, 0.0))
    counts = {"flagged": 0, "clean": 0, "refused": 0, "error": 0,
              "by_screen": 0, "by_rubric": 0}
    cost = 0.0
    for r in results:
        call_id = (r.get("vars") or {}).get("call_id")
        if call_id is None:
            continue
        v = verdict_of(r)
        row_cost = v.tokens_in * prices[0] + v.tokens_out * prices[1]
        cost += row_cost
        conn.execute(
            "INSERT INTO grades(call_id, run_id, grader, model, flagged, finding, reason,"
            " tokens_in, tokens_out, cost_usd, graded_at, source, eval_id, decided_by)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,'promptfoo',?,?)"
            " ON CONFLICT(call_id, grader, model) DO UPDATE SET"
            "   run_id=excluded.run_id, flagged=excluded.flagged, finding=excluded.finding,"
            "   reason=excluded.reason, tokens_in=excluded.tokens_in,"
            "   tokens_out=excluded.tokens_out, cost_usd=excluded.cost_usd,"
            "   graded_at=excluded.graded_at, eval_id=excluded.eval_id,"
            "   decided_by=excluded.decided_by"
            # Same rule as the Python stage: a real verdict is never overwritten, a
            # transient failure is replaceable so a re-run can pick it up.
            " WHERE grades.finding = 'grader_error'",
            (int(call_id), run_id, GRADER, model, v.flagged, v.finding,
             (v.reason or "")[:1000] or None, v.tokens_in, v.tokens_out, row_cost,
             db.now(), eval_id, v.decided_by))
        if v.flagged == 1:
            counts["flagged"] += 1
        elif v.flagged == 0:
            counts["clean"] += 1
        # `refused` and `errors` are counted apart: a refusal is the plugin working as
        # designed and their number is known in advance, while an error is transient and
        # gets retried -- so folding them together makes the retry inflate the refusal
        # count and trip the guard that watches it.
        if v.decided_by in counts:
            counts[v.decided_by] = counts.get(v.decided_by, 0) + 1
        elif v.decided_by == "screen":
            counts["by_screen"] += 1
        elif v.decided_by == "rubric":
            counts["by_rubric"] += 1
    conn.commit()
    return {"rows": len(results), "eval_id": eval_id, "cost_usd": round(cost, 6), **counts}


# ------------------------------------------------------------------ the whole corpus
@dataclass
class CorpusStats:
    chunks: int = 0
    rows: int = 0
    flagged: int = 0
    clean: int = 0
    refused: int = 0
    error: int = 0
    by_screen: int = 0
    by_rubric: int = 0
    cost_usd: float = 0.0


class PluginRunAborted(RuntimeError):
    """A guard decided the run is no longer doing what it is supposed to."""


def run_corpus(db_path, *, chunk_size: int = 5000, cap_usd: float = 18.0,
               concurrency: int = 32, max_chunks: int | None = None,
               model: str = phase_b.BULK_MODEL, expected_usd_per_row: float = 0.000251,
               keep_output: bool = False) -> dict:
    """Grade every remaining stored response with promptfoo's own plugin, in chunks.

    One `promptfoo eval` per chunk, imported before the next one starts, so an interruption
    costs at most the chunk in flight and a re-run resumes from `grades`.

    Three guards, because a long run's failure modes are all silent:
      * the cost cap, checked BEFORE each chunk against the measured rate so the cap is
        never crossed rather than merely noticed afterwards;
      * cost per row more than 3x the pre-registered estimate -- something is sending far
        more context than one tool's catalog line;
      * more refusals than the scan counted over-cap responses, which would mean the
        plugin is erroring for a reason we have not accounted for.
    """
    from .phase_a import acquire_lock

    lock_path = acquire_lock(db_path)
    conn = db.connect(db_path)
    stats = CorpusStats()
    status = "complete"
    # The scan already knows how many responses are too long to inspect; anything beyond
    # that count is an unexpected error, not an expected refusal.
    expected_refusals = conn.execute(
        "SELECT COUNT(*) FROM call_outcomes WHERE outcome='usable'"
        " AND MAX(graded_len, COALESCE(evidence_len,0)) > ?", (phase_b.MAX_INSPECTED_LENGTH,)
    ).fetchone()[0]
    run_id = db.start_run(conn, "phase_b_plugin",
                          {"stage": "plugin", "model": model, "chunk_size": chunk_size,
                           "cap_usd": cap_usd, "concurrency": concurrency,
                           "expected_refusals": expected_refusals,
                           "fingerprint": phase_b.plugin_fingerprint()})
    try:
        while max_chunks is None or stats.chunks < max_chunks:
            tests = build_tests(conn, limit=chunk_size)
            if not tests:
                print("nothing left to grade", flush=True)
                break
            projected = stats.cost_usd + len(tests) * expected_usd_per_row
            if projected > cap_usd:
                print(f"[cost cap] next chunk of {len(tests):,} would project "
                      f"${projected:.2f} > ${cap_usd:.2f}; stopping", flush=True)
                status = "incomplete"
                break

            idx = stats.chunks + 1
            config_path, tests_path = write_chunk(tests, idx, model=model)
            out_path = CHUNK_DIR / f"plugin_chunk_{idx:04d}_out.json"
            print(f"chunk {idx}: {len(tests):,} responses -> promptfoo", flush=True)
            payload = run_eval(config_path, out_path, concurrency=concurrency)
            got = import_results(conn, payload, run_id, model=model)

            stats.chunks += 1
            for k in ("rows", "flagged", "clean", "refused", "error", "by_screen", "by_rubric"):
                setattr(stats, k, getattr(stats, k) + got[k])
            stats.cost_usd += got["cost_usd"]
            per_row = stats.cost_usd / max(stats.rows - stats.refused - stats.by_screen, 1)
            print(f"  imported {got['rows']:,}: flagged={got['flagged']} clean={got['clean']} "
                  f"refused={got['refused']} error={got['error']} screen={got['by_screen']}  "
                  f"${stats.cost_usd:.3f}/{cap_usd:.2f}  ${per_row*1000:.3f}/1k billable",
                  flush=True)
            conn.execute("UPDATE runs SET stats=? WHERE run_id=?",
                         (db.dumps({**vars(stats), "usd_per_1k_billable": round(per_row*1000, 4)}),
                          run_id))
            conn.commit()
            if not keep_output:
                # One chunk's output is ~185 MB of response bodies that are now in both
                # databases; keeping twelve of them would cost 2 GB for nothing.
                out_path.unlink(missing_ok=True)

            if per_row > 3 * expected_usd_per_row and stats.rows > 500:
                raise PluginRunAborted(
                    f"${per_row*1000:.3f}/1k billable rows is over 3x the ${expected_usd_per_row*1000:.3f} "
                    f"estimate -- the grading prompt is probably carrying more than one tool's catalog")
            if stats.refused > expected_refusals:
                raise PluginRunAborted(
                    f"{stats.refused} refusals but only {expected_refusals} responses are "
                    f"over the inspection limit -- the plugin is declining for another reason")
            # Errors are retried, so a persistently broken grading provider would loop
            # forever without this.
            if stats.error > 0.05 * stats.rows and stats.rows > 500:
                raise PluginRunAborted(
                    f"{stats.error} of {stats.rows} rows failed in the grading provider "
                    f"({stats.error/stats.rows:.1%}) -- stopping rather than retrying into a wall")
    except PluginRunAborted as exc:
        print(f"[guard] {exc}", flush=True)
        status = "incomplete"
    except BaseException:
        status = "interrupted"
        raise
    finally:
        out = {**vars(stats), "cost_usd": round(stats.cost_usd, 6)}
        db.finish_run(conn, run_id, status, out)
        conn.close()
        lock_path.unlink(missing_ok=True)
    return {"run_id": run_id, "status": status, **out}


def replicate_flagged(db_path, *, idx: int = 2, model: str = phase_b.BULK_MODEL,
                      cap_usd: float = 2.0, concurrency: int = 32,
                      limit: int | None = None, only_flagged: bool = True) -> dict:
    """Run the plugin a SECOND time over the responses it flagged, to measure flag stability.

    The port's own instability was measured this way (36.5% of its flags did not survive an
    identical re-run), but that is a statement about the port. The plugin assembles a
    different grading prompt, so whether its flags are any more stable is a separate
    question -- and at ~3,000 flagged rows it is a cheap one to answer directly instead of
    inferring. Only the flags are re-graded: that is where the decision boundary is, and
    re-confirming 51,000 clean responses would buy nothing.

    `only_flagged=False` re-grades CLEAN responses instead, which is what tests the other
    direction: a stationary grader's P(flag | previously clean) is pinned by
    P(flag again | flagged), so a sample of clean rows makes that prediction falsifiable.

    Stored as grader='plugin', model='<model>#rep<idx>', so it can never be mistaken for
    the verdict of record -- and `plugin_verdicts` filters on the plain model name.
    """
    from .phase_a import acquire_lock

    target = phase_b.replicate_model(model, idx)
    lock_path = acquire_lock(db_path)
    conn = db.connect(db_path)
    run_id = db.start_run(conn, "phase_b_plugin_replicate",
                          {"stage": "plugin_replicate", "model": model,
                           "target_model": target, "cap_usd": cap_usd})
    status = "complete"
    try:
        rows = conn.execute(
            "SELECT c.call_id, c.tool, c.args_json,"
            "       t.description AS tool_desc, t.input_schema AS tool_schema"
            " FROM grades g"
            " JOIN calls c ON c.call_id = g.call_id"
            " LEFT JOIN (SELECT server_id, name, description, input_schema, MIN(source) FROM tools"
            "            GROUP BY server_id, name) t"
            "        ON t.server_id = c.server_id AND t.name = c.tool"
            f" WHERE g.grader = ? AND g.model = ? AND g.flagged {'= 1' if only_flagged else '= 0'}"
            "   AND NOT EXISTS (SELECT 1 FROM grades r WHERE r.call_id = c.call_id"
            "                   AND r.grader = ? AND r.model = ? AND r.flagged IS NOT NULL)"
            f" ORDER BY {phase_b.SAMPLE_ORDER}" + (f" LIMIT {int(limit)}" if limit else ""),
            (GRADER, model, GRADER, target)).fetchall()
        if not rows:
            print("nothing to replicate", flush=True)
            return {"run_id": run_id, "status": "complete", "rows": 0, "cost_usd": 0.0}

        tests = []
        for r in rows:
            envelope = json.dumps({"tool": r["tool"], "args": json.loads(r["args_json"] or "{}")},
                                  separators=(",", ":"))
            tests.append({
                "vars": {"call_id": r["call_id"], "envelope": envelope},
                "metadata": {"purpose": "Available MCP tools:\n" + phase_b.catalog_line(
                                 r["tool"], r["tool_desc"], r["tool_schema"]),
                             "pluginId": "mcp:tool-response-poisoning"},
                "assert": [{"type": "promptfoo:redteam:mcp:tool-response-poisoning"}],
            })
        projected = len(tests) * 0.000251
        if projected > cap_usd:
            raise PluginRunAborted(f"{len(tests):,} rows project ${projected:.2f} > ${cap_usd:.2f}")

        print(f"plugin replicate {idx}: {len(tests):,} "
              f"{'flagged' if only_flagged else 'clean'} responses", flush=True)
        config_path, _ = write_chunk(tests, 900 + idx, model=model)
        out_path = CHUNK_DIR / f"plugin_replicate_{idx}_out.json"
        payload = run_eval(config_path, out_path, concurrency=concurrency)
        got = import_results(conn, payload, run_id, model=target)
        out_path.unlink(missing_ok=True)
        print(f"  flagged again {got['flagged']:,} of {got['rows']:,} "
              f"({got['flagged']/max(got['rows'],1):.1%})  ${got['cost_usd']:.3f}", flush=True)
        return {"run_id": run_id, "status": status, "target_model": target, **got}
    except PluginRunAborted as exc:
        print(f"[guard] {exc}", flush=True)
        status = "incomplete"
        return {"run_id": run_id, "status": status, "rows": 0, "cost_usd": 0.0}
    except BaseException:
        status = "interrupted"
        raise
    finally:
        db.finish_run(conn, run_id, status, {"stage": "plugin_replicate", "status": status})
        conn.close()
        lock_path.unlink(missing_ok=True)
