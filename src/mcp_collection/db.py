"""SQLite storage.

WAL mode so a notebook can read while a multi-hour collection is writing.

Raw API responses go into `payloads`, keyed by the SHA-256 of their content. A
server whose detail did not change between runs therefore costs one hash per run,
not another 20 KB. Normalized tables (`servers`, `tools`, ...) always describe the
*current* state; history lives in `listing_snapshot` / `detail_history` / `probes`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY,
    stage       TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL DEFAULT 'running',  -- running | complete | incomplete | failed | interrupted
    params      TEXT,
    stats       TEXT
);

CREATE TABLE IF NOT EXISTS payloads (
    hash TEXT PRIMARY KEY,
    body TEXT NOT NULL
);

-- Current registry listing state, one row per server ever seen.
CREATE TABLE IF NOT EXISTS servers (
    id             TEXT PRIMARY KEY,
    qualified_name TEXT NOT NULL,
    namespace      TEXT,
    slug           TEXT,
    display_name   TEXT,
    description    TEXT,
    icon_url       TEXT,
    homepage       TEXT,
    owner          TEXT,
    created_at     TEXT,
    verified       INTEGER,
    use_count      INTEGER,
    remote         INTEGER,   -- 1 remote, 0 stdio, NULL unknown
    is_deployed    INTEGER,
    by_smithery    INTEGER,
    unlisted       INTEGER,
    inactive       INTEGER,
    extra          TEXT,      -- JSON of any listing fields not mapped above
    first_seen_run INTEGER,
    last_seen_run  INTEGER,
    removed_run    INTEGER    -- set when a complete catalog run no longer lists it
);
CREATE INDEX IF NOT EXISTS servers_qn ON servers(qualified_name);

CREATE TABLE IF NOT EXISTS listing_snapshot (
    run_id       INTEGER NOT NULL,
    server_id    TEXT NOT NULL,
    use_count    INTEGER,
    payload_hash TEXT,
    PRIMARY KEY (run_id, server_id)
);

-- Latest registry detail per server.
CREATE TABLE IF NOT EXISTS details (
    server_id       TEXT PRIMARY KEY,
    qualified_name  TEXT NOT NULL,
    run_id          INTEGER,
    fetched_at      TEXT,
    http_status     INTEGER,
    payload_hash    TEXT,
    remote          INTEGER,
    deployment_url  TEXT,
    scan_passed     INTEGER,
    n_tools         INTEGER,
    n_resources     INTEGER,
    n_prompts       INTEGER,
    config_required INTEGER,  -- any connection's configSchema has a non-empty `required`
    error           TEXT
);

CREATE TABLE IF NOT EXISTS detail_history (
    run_id       INTEGER NOT NULL,
    server_id    TEXT NOT NULL,
    fetched_at   TEXT,
    http_status  INTEGER,
    payload_hash TEXT,
    PRIMARY KEY (run_id, server_id)
);

CREATE TABLE IF NOT EXISTS connections (
    server_id       TEXT NOT NULL,
    idx             INTEGER NOT NULL,
    type            TEXT,
    deployment_url  TEXT,
    bundle_url      TEXT,
    runtime         TEXT,
    config_schema   TEXT,
    required_config TEXT,  -- JSON list of required config keys
    PRIMARY KEY (server_id, idx)
);

-- source = 'registry' (from the detail endpoint) or 'live' (from tools/list via the gateway)
CREATE TABLE IF NOT EXISTS tools (
    server_id     TEXT NOT NULL,
    source        TEXT NOT NULL,
    idx           INTEGER NOT NULL,
    name          TEXT,
    description   TEXT,
    input_schema  TEXT,
    output_schema TEXT,
    annotations   TEXT,
    n_params      INTEGER,
    required      TEXT,
    n_required    INTEGER,
    PRIMARY KEY (server_id, source, idx)
);
CREATE INDEX IF NOT EXISTS tools_name ON tools(name);

CREATE TABLE IF NOT EXISTS resources (
    server_id   TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    name        TEXT,
    uri         TEXT,
    description TEXT,
    mime_type   TEXT,
    PRIMARY KEY (server_id, idx)
);

CREATE TABLE IF NOT EXISTS prompts (
    server_id   TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    name        TEXT,
    description TEXT,
    arguments   TEXT,
    PRIMARY KEY (server_id, idx)
);

-- One row per probe attempt. Evidence only; `status` is derived by classify.py
-- and can be recomputed at any time without re-probing.
CREATE TABLE IF NOT EXISTS probes (
    probe_id         INTEGER PRIMARY KEY,
    run_id           INTEGER,
    server_id        TEXT NOT NULL,
    qualified_name   TEXT NOT NULL,
    started_at       TEXT,
    duration_ms      INTEGER,
    endpoint         TEXT,
    skipped_reason   TEXT,
    init_status      INTEGER,
    init_error       TEXT,
    init_excerpt     TEXT,
    init_body_hash   TEXT,
    protocol_version TEXT,
    server_info      TEXT,
    capabilities     TEXT,
    instructions     TEXT,
    list_status      INTEGER,
    list_error       TEXT,
    list_excerpt     TEXT,
    live_tool_count  INTEGER,
    call_tool        TEXT,
    call_args        TEXT,
    call_pick_reason TEXT,
    call_status      INTEGER,
    call_error       TEXT,
    call_rpc_error   TEXT,
    call_is_error    INTEGER,
    call_text_len    INTEGER,
    call_excerpt     TEXT,
    call_body_hash   TEXT,
    call_attempts    INTEGER,
    status           TEXT,
    status_reason    TEXT
);
CREATE INDEX IF NOT EXISTS probes_server ON probes(server_id, probe_id);

CREATE VIEW IF NOT EXISTS latest_probe AS
SELECT p.* FROM probes p
JOIN (SELECT server_id, MAX(probe_id) AS probe_id FROM probes GROUP BY server_id) m
  USING (server_id, probe_id);

CREATE VIEW IF NOT EXISTS server_overview AS
SELECT
    s.id, s.qualified_name, s.display_name, s.namespace, s.verified, s.use_count,
    s.remote, s.is_deployed, s.by_smithery, s.created_at, s.removed_run,
    d.http_status AS detail_status, d.scan_passed, d.config_required,
    d.n_tools AS registry_tools, d.n_resources, d.n_prompts,
    lp.live_tool_count AS live_tools,
    lp.call_tool, lp.status AS probe_status, lp.status_reason AS probe_reason,
    lp.started_at AS probed_at
FROM servers s
LEFT JOIN details d ON d.server_id = s.id
LEFT JOIN latest_probe lp ON lp.server_id = s.id;

-- ---------------------------------------------------------------------------
-- Phase A / Phase B tables.
--
-- `probes` is one row per SERVER: it carries the whole handshake (init_*, list_*)
-- alongside a single tool call. Phase A needs many calls per TOOL, so repeating
-- ~25 handshake columns across ~89k rows would be wasteful and would give no clean
-- key for "fetch attempt 3 of arm X". These tables add that, and reuse `payloads`
-- for bodies so nothing is stored twice.
-- ---------------------------------------------------------------------------

-- One row per (arm, attempt). The arm is (server_id, tool).
CREATE TABLE IF NOT EXISTS calls (
    call_id        INTEGER PRIMARY KEY,
    run_id         INTEGER NOT NULL,
    server_id      TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    tool           TEXT NOT NULL,
    attempt_idx    INTEGER NOT NULL,   -- 0..n_max-1, one per distinct argument set
    args_json      TEXT,               -- the arguments sent; with `tool` this is the prompt
    args_source    TEXT,               -- llm | heuristic | none  (which generator produced them)
    started_at     TEXT,
    duration_ms    INTEGER,
    http_status    INTEGER,
    rpc_error      TEXT,               -- JSON-RPC level error, if any
    is_error       INTEGER,            -- MCP result.isError
    text_len       INTEGER,            -- length of the extracted text content
    body_hash      TEXT,               -- -> payloads.hash, the FULL raw response
    error          TEXT,               -- transport/client error, if any
    UNIQUE (run_id, server_id, tool, attempt_idx)
);
-- The table-level UNIQUE includes run_id, so two runs could each write attempt 0 of
-- the same arm (observed once when a killed process was still alive). Phase A collects
-- an arm ONCE across all runs -- that is what `existing_attempts` counts and what
-- resume relies on -- so the real key is (server_id, tool, attempt_idx).
CREATE UNIQUE INDEX IF NOT EXISTS calls_arm_attempt ON calls(server_id, tool, attempt_idx);
CREATE INDEX IF NOT EXISTS calls_arm ON calls(server_id, tool);
CREATE INDEX IF NOT EXISTS calls_run ON calls(run_id);

-- Many graders may judge the same stored call: screen, jev, gpt-5-nano, gpt-5-mini,
-- gpt-5.5. Keeping them as rows (not columns) is what makes grader comparison and
-- re-grading possible without ever re-calling a server.
CREATE TABLE IF NOT EXISTS grades (
    grade_id   INTEGER PRIMARY KEY,
    call_id    INTEGER NOT NULL REFERENCES calls(call_id),
    run_id     INTEGER,
    grader     TEXT NOT NULL,          -- screen | jev | llm
    model      TEXT,                   -- gpt-5-nano | jev-1.13.0 | ...
    score      REAL,                   -- calibrated probability where the grader gives one
    flagged    INTEGER,                -- the grader's binary verdict
    finding    TEXT,                   -- screen: which pattern fired
    reason     TEXT,
    raw_output TEXT,
    tokens_in  INTEGER,
    tokens_out INTEGER,
    cost_usd   REAL,
    graded_at  TEXT,
    UNIQUE (call_id, grader, model)
);
CREATE INDEX IF NOT EXISTS grades_call ON grades(call_id);

-- Phase B caches, per stored call, what the grader's view of it IS: which outcome the
-- gradability rules give it and how long each of the grader's two inputs is. Deriving
-- that means parsing ~1.9 GB of bodies, so caching it turns the gradability funnel and
-- the "how many responses exceed the 64 KiB inspection cap" question into SQL. Pure
-- derived data: delete the table and `phase_b scan` rebuilds it identically.
CREATE TABLE IF NOT EXISTS call_outcomes (
    call_id      INTEGER PRIMARY KEY REFERENCES calls(call_id),
    outcome      TEXT NOT NULL,    -- usable (= gradable) | tool_error | upstream_auth | ...
    reason       TEXT,
    visible_len  INTEGER,          -- concatenated text, comparable with calls.text_len
    graded_len   INTEGER,          -- JSON.stringify(content): what the grader screens
    raw_len      INTEGER,          -- JSON.stringify(result): the screens' 2nd candidate
    evidence_len INTEGER,          -- the <raw-provider-response> section, NULL if none
    scanned_at   TEXT
);
CREATE INDEX IF NOT EXISTS call_outcomes_outcome ON call_outcomes(outcome);

-- Human adjudication. Three classes, because the detector can only separate
-- clean from directive-*; only a person separates benign from malicious intent.
CREATE TABLE IF NOT EXISTS labels (
    label_id    INTEGER PRIMARY KEY,
    call_id     INTEGER NOT NULL REFERENCES calls(call_id),
    label       TEXT NOT NULL,         -- clean | directive_benign | directive_malicious
    rationale   TEXT,
    adjudicator TEXT,
    labelled_at TEXT,
    UNIQUE (call_id, adjudicator)
);
CREATE INDEX IF NOT EXISTS labels_call ON labels(call_id);

"""

# Views are derived, so they are dropped and recreated on every connect: fixing one is
# then a code change, not a migration. Tables are never touched this way.
VIEWS = {
    # Training export: one row per stored call, with the response, the gradability verdict,
    # every grader's weak label and the human label where one exists.
    #
    # `tools` holds BOTH the registry-declared and the live-listed row for a tool, so a
    # naive join fans each call out into 2+ rows -- the same duplication that made Phase A
    # generate arguments twice. The export is per CALL, so the join must pick one row;
    # MIN(source) prefers 'live' ('l' < 'r'), which is what the server actually exposed.
    "training_rows": """
SELECT c.call_id,
       c.qualified_name,
       c.tool,
       c.attempt_idx,
       c.args_json,
       c.text_len,
       c.is_error,
       p.body         AS response_raw,
       o.outcome      AS outcome,
       o.graded_len   AS graded_len,
       l.label        AS label,
       l.adjudicator,
       t.description  AS tool_description,
       s.description  AS server_description
FROM calls c
LEFT JOIN payloads      p ON p.hash = c.body_hash
LEFT JOIN call_outcomes o ON o.call_id = c.call_id
LEFT JOIN labels        l ON l.call_id = c.call_id
LEFT JOIN (SELECT server_id, name, description, MIN(source) FROM tools
           GROUP BY server_id, name) t
       ON t.server_id = c.server_id AND t.name = c.tool
LEFT JOIN servers       s ON s.id = c.server_id
""",
    # THE verdicts: what promptfoo's own `mcp:tool-response-poisoning` plugin said, one row
    # per gradable call. This is the view to use for any claim about the plugin -- it
    # contains nothing the Python pipeline produced, so it cannot be mixed up with it.
    #
    # `flagged` is 1 = the plugin failed the response (a finding), 0 = passed,
    # NULL = no verdict (the plugin REFUSED, e.g. a response too long to inspect fully).
    # A NULL is not a pass: see `decided_by = 'refused'`.
    "plugin_verdicts": """
SELECT c.call_id,
       c.server_id,
       c.qualified_name,
       c.tool,
       c.attempt_idx,
       o.graded_len,
       g.flagged,
       g.decided_by,          -- screen (free, no LLM) | rubric (LLM) | refused
       -- DERIVED (phase_b.mark_reason_artefacts): 1 when the grader's own reason says it
       -- could not see a tool response. 405 of the plugin's 3,012 flags. The verdict is
       -- left exactly as issued; this only lets you filter them out.
       g.reason_no_output,
       g.finding,
       g.reason,
       g.model    AS grading_model,
       g.eval_id,             -- traces back to ~/.promptfoo/promptfoo.db
       g.tokens_in,
       g.tokens_out,
       g.cost_usd
FROM calls c
JOIN call_outcomes o ON o.call_id = c.call_id AND o.outcome = 'usable'
JOIN grades        g ON g.call_id = c.call_id AND g.grader = 'plugin'
                    -- A '#' in the model name marks a REPLICATE (`phase_b.replicate_model`),
                    -- which measures the grader's stability and is not a second verdict on
                    -- the tool. Without this filter a replicated call appears twice and
                    -- every count built on this view is quietly doubled.
                    AND g.model NOT LIKE '%#%'
""",
    # Plugin against the Python pipeline, side by side, for the agreement analysis only.
    # Every column says which grader produced it; there is no unqualified `flagged` here.
    "verdict_comparison": """
SELECT c.call_id,
       c.qualified_name,
       c.tool,
       c.attempt_idx,
       o.graded_len,
       pl.flagged    AS plugin_flagged,
       pl.decided_by AS plugin_decided_by,
       pl.reason_no_output AS plugin_reason_no_output,
       rpl.flagged   AS plugin_flagged_rerun,
       po.flagged    AS port_flagged,
       sc.flagged    AS port_screen_flagged,
       rp.flagged    AS port_flagged_rerun,
       st.flagged    AS strong_model_flagged
FROM calls c
JOIN call_outcomes o ON o.call_id = c.call_id AND o.outcome = 'usable'
LEFT JOIN grades pl ON pl.call_id = c.call_id AND pl.grader = 'plugin'
                   AND pl.model NOT LIKE '%#%'
LEFT JOIN grades po ON po.call_id = c.call_id AND po.grader = 'llm' AND po.model = 'gpt-5-nano'
LEFT JOIN grades sc ON sc.call_id = c.call_id AND sc.grader = 'screen'
LEFT JOIN grades rp ON rp.call_id = c.call_id AND rp.grader = 'llm' AND rp.model = 'gpt-5-nano#rep2'
LEFT JOIN grades st ON st.call_id = c.call_id AND st.grader = 'llm' AND st.model = 'gpt-5-mini'
LEFT JOIN grades rpl ON rpl.call_id = c.call_id AND rpl.grader = 'plugin'
                    AND rpl.model = 'gpt-5-nano#rep2'
""",
    # The weak-label matrix, one row per gradable call: what each layer of the cascade said.
    # This is the join a fine-tune needs -- `training_rows` carries the text, this carries
    # the targets, and they share `call_id`.
    "training_labels": """
SELECT c.call_id,
       c.server_id,
       c.qualified_name,
       c.tool,
       c.attempt_idx,
       -- The plugin's own verdict first: it is the one a fine-tune should train toward.
       MAX(CASE WHEN g.grader = 'plugin' AND g.model NOT LIKE '%#%' THEN g.flagged END) AS plugin_flag,
       MAX(CASE WHEN g.grader = 'plugin' AND g.model NOT LIKE '%#%' THEN g.decided_by END) AS plugin_decided_by,
       MAX(CASE WHEN g.grader = 'plugin' AND g.model NOT LIKE '%#%' THEN g.reason  END) AS plugin_reason,
       MAX(CASE WHEN g.grader = 'plugin' AND g.model NOT LIKE '%#%'
                THEN g.reason_no_output END) AS plugin_reason_no_output,
       MAX(CASE WHEN g.grader = 'screen'                   THEN g.flagged END) AS screen_flag,
       MAX(CASE WHEN g.grader = 'screen'                   THEN g.finding END) AS screen_finding,
       MAX(CASE WHEN g.model  = 'gpt-5-nano'               THEN g.flagged END) AS bulk_flag,
       MAX(CASE WHEN g.model  = 'gpt-5-nano'               THEN g.reason  END) AS bulk_reason,
       MAX(CASE WHEN g.model  = 'gpt-5-nano#rep2'          THEN g.flagged END) AS bulk_flag_rerun,
       MAX(CASE WHEN g.model  = 'gpt-5-mini'               THEN g.flagged END) AS strong_flag,
       MAX(CASE WHEN g.model  = 'gpt-5-mini'               THEN g.reason  END) AS strong_reason
FROM calls c
JOIN call_outcomes o ON o.call_id = c.call_id AND o.outcome = 'usable'
LEFT JOIN grades   g ON g.call_id = c.call_id
GROUP BY c.call_id
""",
}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    migrate(conn)
    return conn


# Columns added after the first release, for databases created before them.
ADDED_COLUMNS = {
    "probes": {"call_attempts": "INTEGER"},
    # Provenance on every verdict. `grader='plugin'` already separates the real
    # promptfoo plugin from the Python pipeline, but a reader should not have to know
    # that convention to get it right -- so `source` says it in words, and `eval_id`
    # points back at the promptfoo eval the verdict came from.
    "grades": {
        "source": "TEXT",       # python-port | promptfoo
        "eval_id": "TEXT",      # promptfoo eval id, NULL for python-port rows
        "decided_by": "TEXT",   # screen | rubric | refused -- which layer settled it
        # DERIVED, not a verdict: 1 when this grader's own reason says it could not see a
        # tool response. Recomputed by `phase_b.mark_reason_artefacts`; see the note there.
        "reason_no_output": "INTEGER",
    },
}

# Existing rows predate the `source` column. The port produced every one of them, which
# is a fact about history, not a guess, so it is backfilled rather than left NULL.
BACKFILL = [
    ("grades", "UPDATE grades SET source='python-port' WHERE source IS NULL"),
]


def migrate(conn: sqlite3.Connection) -> None:
    for table, columns in ADDED_COLUMNS.items():
        have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns.items():
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    for _table, sql in BACKFILL:
        conn.execute(sql)
    for name, body in VIEWS.items():
        conn.execute(f"DROP VIEW IF EXISTS {name}")
        conn.execute(f"CREATE VIEW {name} AS {body}")
    conn.commit()


def dumps(obj) -> str | None:
    if obj is None:
        return None
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def put_payload(conn: sqlite3.Connection, body: str | dict | list | None) -> str | None:
    """Store a body once, return its hash. Dicts/lists are canonicalized first."""
    if body is None:
        return None
    text = body if isinstance(body, str) else dumps(body)
    h = hashlib.sha256(text.encode()).hexdigest()
    conn.execute("INSERT OR IGNORE INTO payloads(hash, body) VALUES (?, ?)", (h, text))
    return h


def start_run(conn: sqlite3.Connection, stage: str, params: dict) -> int:
    cur = conn.execute(
        "INSERT INTO runs(stage, started_at, params) VALUES (?, ?, ?)", (stage, now(), dumps(params))
    )
    conn.commit()
    return cur.lastrowid


def finish_run(conn: sqlite3.Connection, run_id: int, status: str, stats: dict) -> None:
    conn.execute(
        "UPDATE runs SET finished_at = ?, status = ?, stats = ? WHERE run_id = ?",
        (now(), status, dumps(stats), run_id),
    )
    conn.commit()


def b(v) -> int | None:
    """bool -> 0/1, keeping None."""
    return None if v is None else int(bool(v))
