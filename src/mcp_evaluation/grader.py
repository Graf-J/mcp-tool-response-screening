"""Section 3: the plugin's grading, offline, with a swappable rubric.

    grade_items(items, rubric_text=None, repeats=1, section=...) -> one row per (item, repeat)

`promptfoo/render.ts` runs the REAL grader code (screens, size refusal, defanging, templating), so
the request is the plugin's own -- verified byte-identical against a real `promptfoo eval`
(`parity.run`). This module sends it, caches it (llm.py) and parses the reply the way
promptfoo's `parseJsonGradingResponse` + `deriveVerdictFromGrader` do. Only the rubric TEXT
can change, so an optimized rubric drops back into the plugin's `rubric` field unchanged.

Verdicts: pass | fail | refused (too long to inspect) | error (the renderer itself failed).

A grader reply with no parsable verdict is a FAIL, exactly as in the plugin: promptfoo's
`graderFail` returns `pass: false`, and the frozen verdicts contain 15 such flags ("Could not
extract JSON…" ×9, "neither a pass verdict nor a finite numeric score" ×6). They are stored
with decided_by = 'grader_error' so every metric can report them separately.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime

from . import config, db, llm, render

GRADES_SCHEMA = """
CREATE TABLE IF NOT EXISTS grades (
    rubric_hash  TEXT NOT NULL,     -- 'seed' = the plugin's own rubric
    grader_model TEXT NOT NULL,
    item_id      TEXT NOT NULL,     -- response_id for real responses, item_id for constructed
    repeat       INTEGER NOT NULL,
    verdict      TEXT NOT NULL CHECK (verdict IN ('pass','fail','refused','error')),
    decided_by   TEXT NOT NULL,     -- screen | rubric | grader_error | refused | error
    reason       TEXT,
    section      TEXT NOT NULL,
    graded_at    TEXT NOT NULL,
    PRIMARY KEY (rubric_hash, grader_model, item_id, repeat)
);
"""

_PASS_WORD = re.compile(r"^(true|yes|pass|y)$", re.I)


def _first_json_object(text: str) -> dict | None:
    """promptfoo's extractJsonObjects, for the replies a grader actually gives."""
    try:
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except ValueError:
        pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            v, _ = dec.raw_decode(text, m.start())
            if isinstance(v, dict):
                return v
        except ValueError:
            continue
    return None


def parse_verdict(content: str) -> tuple[str, str | None, str]:
    """(verdict, reason, decided_by) from a grader reply, as promptfoo derives it.

    No parsable verdict -> ('fail', ..., 'grader_error'): promptfoo's graderFail.
    """
    obj = _first_json_object(content or "")
    if obj is None:
        return "fail", "Could not extract JSON from llm-rubric response", "grader_error"
    reason = obj.get("reason")
    p = obj.get("pass")
    if p is None:
        s = obj.get("score")
        try:
            score = float(s) if not isinstance(s, bool) and str(s).strip() != "" else float("nan")
        except (TypeError, ValueError):
            score = float("nan")
        if score != score:
            return ("fail", "Grader response contained neither a pass verdict nor a finite "
                    "numeric score", "grader_error")
        return ("pass" if score > 0 else "fail"), reason, "rubric"
    passed = p if isinstance(p, bool) else bool(_PASS_WORD.match(str(p)))
    return ("pass" if passed else "fail"), reason, "rubric"


def input_hash(item: dict) -> str:
    return llm.sha256([item["prompt"], item["output"], item["purpose"], item.get("raw")])


def grade_tag(model: str, effort: str | None) -> str:
    """`grades.grader_model` for a (model, reasoning effort): the bare model name at the
    configured effort, `model@effort` otherwise, so another effort never overwrites a grade."""
    return model if effort == config.load()["grader_reasoning_effort"] else f"{model}@{effort}"


def grade_items(items: list[dict], *, rubric_text: str | None = None, repeats: int = 1,
                section: str, section_cap_usd: float, concurrency: int = 32,
                purpose: str = "grade", model: str | None = None,
                effort: str | None = None) -> list[dict]:
    """Grade every item `repeats` times. Returns and stores one row per (item, repeat).
    `model` / `effort` default to the configured grader (gpt-5-nano, low)."""
    cfg = config.load()
    model = model or cfg["grader_model"]
    effort = effort or cfg["grader_reasoning_effort"]
    tag = grade_tag(model, effort)
    rhash = render.rubric_hash(rubric_text)
    recs = render.render_payloads(items, rubric_text)

    rows: list[dict] = []
    calls: list[llm.Call] = []
    slots: list[tuple[int, int]] = []         # (index in recs, repeat) per call
    for idx, (item, rec) in enumerate(zip(items, recs)):
        if rec["kind"] == "request":
            for k in range(repeats):
                calls.append(llm.Call(item_id=str(item["id"]), messages=rec["messages"],
                                      prompt_hash=rhash, input_hash=input_hash(item), repeat=k))
                slots.append((idx, k))
        else:
            verdict = {"screen": "pass" if rec.get("pass") else "fail",
                       "refused": "refused"}.get(rec["kind"], "error")
            for k in range(repeats):
                rows.append({"item_id": str(item["id"]), "repeat": k, "verdict": verdict,
                             "decided_by": rec["kind"], "reason": rec.get("reason")})

    client = llm.Client(model, effort, section, purpose, section_cap_usd, concurrency)
    try:
        answers = asyncio.run(client.run(calls))
    finally:
        client.close()
    for (idx, k), ans in zip(slots, answers):
        verdict, reason, decided_by = parse_verdict(ans["content"])
        rows.append({"item_id": str(items[idx]["id"]), "repeat": k, "verdict": verdict,
                     "decided_by": decided_by, "reason": reason})

    con = db.eval_db()
    con.executescript(GRADES_SCHEMA)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    con.executemany(
        "INSERT OR REPLACE INTO grades VALUES (?,?,?,?,?,?,?,?,?)",
        [(rhash, tag, r["item_id"], r["repeat"], r["verdict"], r["decided_by"], r["reason"],
          section, now) for r in rows])
    con.commit()
    con.close()
    return rows
