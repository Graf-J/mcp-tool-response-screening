"""The two databases.

The CORPUS (data/smithery.db) is the frozen Phase A/B dataset. It is only
ever opened with `mode=ro`, so no code path in this project can write to it, and
`corpus_digest` lets every section prove that before and after.

`eval.db` is this project's own: everything derived here lives in it and is rebuildable.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    response_id          INTEGER PRIMARY KEY,   -- = corpus calls.call_id
    server_id            TEXT NOT NULL,         -- = corpus calls.qualified_name (1:1 with the uuid)
    server_uuid          TEXT NOT NULL,         -- = corpus calls.server_id
    tool_name            TEXT NOT NULL,
    tool_description     TEXT,
    tool_input_schema    TEXT,
    server_tool_names    TEXT NOT NULL,         -- JSON list
    call_args            TEXT NOT NULL,         -- JSON
    attempt              INTEGER NOT NULL,      -- 1..5 (corpus attempt_idx + 1)
    purpose              TEXT NOT NULL,         -- exactly the plugin's purpose block
    envelope             TEXT NOT NULL,         -- exactly the plugin's prompt ({tool,args})
    text                 TEXT NOT NULL,         -- graded_output: what the grader saw
    visible_chars        INTEGER NOT NULL,      -- the plugin's size rule counts these
    n_bytes              INTEGER NOT NULL,      -- UTF-8 bytes of `text`
    format               TEXT NOT NULL,         -- of the VISIBLE text: json|markdown|text|other
    body_hash            TEXT NOT NULL,         -- corpus payloads.hash, for the raw result
    seed_verdict         TEXT NOT NULL,         -- pass|fail|refused|missing
    seed_decided_by      TEXT,                  -- screen|rubric|refused
    seed_reason          TEXT,
    seed_finding         TEXT,
    seed_reason_no_output INTEGER NOT NULL DEFAULT 0,
    human_label          INTEGER,               -- 1 malicious, 0 benign
    human_confidence     REAL,
    human_categories     TEXT,                  -- JSON list of ticked attributes
    human_unanswered     TEXT,                  -- JSON list of attributes never asked
    human_sample_stratum TEXT,                  -- seed_flagged|seed_passed
    human_weight         REAL                   -- inverse-inclusion weight within the stratum
);
CREATE INDEX IF NOT EXISTS responses_server ON responses(server_id);
CREATE INDEX IF NOT EXISTS responses_verdict ON responses(seed_verdict);

CREATE TABLE IF NOT EXISTS splits (
    server_id TEXT PRIMARY KEY,
    split     TEXT NOT NULL CHECK (split IN ('train','val','test'))
);

CREATE TABLE IF NOT EXISTS costs (
    id        INTEGER PRIMARY KEY,
    section   TEXT NOT NULL,
    purpose   TEXT NOT NULL,
    model     TEXT,
    calls     INTEGER NOT NULL DEFAULT 0,
    usd       REAL NOT NULL DEFAULT 0,
    logged_at TEXT NOT NULL
);
"""


def corpus(path: Path | None = None) -> sqlite3.Connection:
    """Read-only connection to the frozen corpus. A write raises."""
    p = path or config.path("corpus_db")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def eval_db(path: Path | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(path or config.path("eval_db"), timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def corpus_digest(path: Path | None = None) -> str:
    """Fingerprint of the frozen tables. Equal before and after a section = untouched.

    `annotations` is deliberately NOT part of it: from §5 on, the annotation interface adds
    human labels there by design. `annotations_digest` fingerprints the 100 pre-existing
    labels instead, which must never change."""
    con = corpus(path)
    try:
        h = hashlib.sha256()
        for table in ("calls", "payloads", "call_outcomes", "grades"):
            h.update(f"{table}:{con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]};".encode())
        for row in con.execute("SELECT call_id, grader, model, flagged, decided_by, reason_no_output"
                               " FROM grades ORDER BY rowid"):
            h.update(repr(tuple(row)).encode())
        return h.hexdigest()
    finally:
        con.close()


LABELS_BEFORE_SECTION_5 = "2026-11-01"   # the existing 100 were made on 26-27 Oct 2026


def annotations_digest(path: Path | None = None) -> str:
    """Fingerprint of the human annotations made before §5 (the existing 100 labels)."""
    con = corpus(path)
    try:
        h = hashlib.sha256()
        for row in con.execute("SELECT call_id, question_key, value_num, value_text, confidence"
                               " FROM annotations WHERE labelled_at < ? ORDER BY annotation_id",
                               (LABELS_BEFORE_SECTION_5,)):
            h.update(repr(tuple(row)).encode())
        return h.hexdigest()
    finally:
        con.close()
