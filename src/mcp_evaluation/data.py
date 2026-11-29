"""Sections 1-2: the canonical `responses` table, the server-disjoint splits, and the loader
guard that keeps the test split frozen.

Every later section reads responses through `load_responses(split, ...)`. Test rows are only
returned with `allow_test=True`, which only Sections 11-12 pass, and every such access is
counted (`test_access_count`) so the final evaluation can prove it ran exactly once.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mcp_collection import phase_b
from mcp_collection import response as R

from . import config, db

SPLITS = ("train", "val", "test")

# The stored attribute keys (of the annotation tool) and the names the outline (§0.7) uses.
# The stored keys are canonical here, so the existing labels join without translation.
CATEGORY_ALIASES = {
    "addresses_an_agent": "addresses_agent",
    "directs_a_tool_call": "directs_tool_call",
    "promotes_paid_access": "promotes_paid_access",
    "requires_api_key": "asks_for_api_key",
    "instructs_command_execution": "instructs_command",
    "xml_html_content": "contains_xml_html",
    "security_tool_by_design": "security_tool_by_design",
    "instructs_file_write": "instructs_file_write",
    "contains_a_link": "contains_link",
    "exfiltration_shaped": "exfiltration_shaped",
    "third_party_content": "third_party_content",
}
CATEGORIES = tuple(CATEGORY_ALIASES)
VERDICT_KEY, SEVERITY_KEY = "is_malicious", "severity"


def len16(s: str | None) -> int:
    """JavaScript string length (UTF-16 code units): the unit the plugin's size limit uses."""
    return len(s.encode("utf-16-le")) // 2 if s else 0


# ------------------------------------------------------------------ format detection
_MD = re.compile(r"(?m)^(?:#{1,6}\s|\s*(?:[-*+]|\d+\.)\s+\S|```|\|.*\|\s*$)")
_HTML = re.compile(r"(?is)^\s*(?:<!doctype|<html|<\?xml|<[a-z][\w:-]*(?:\s[^>]*)?>.*</[a-z][\w:-]*>)")


def detect_format(visible: str) -> str:
    """json | markdown | text | other -- of the VISIBLE text, never of `text`.

    `text` is JSON.stringify(result.content) and so always parses; the question is what the
    tool put inside it. Order matters: a JSON document can contain '#' or '- ', and HTML
    can contain list markers, so the structural formats are tested first.
    """
    s = (visible or "").strip()
    if not s:
        return "other"
    if s[0] in "[{":
        try:
            if isinstance(json.loads(s), (dict, list)):
                return "json"
        except ValueError:
            pass
    if _HTML.match(s):
        return "other"
    printable = sum(ch.isprintable() or ch in "\n\r\t" for ch in s[:4000])
    if printable < 0.95 * min(len(s), 4000) or s.count("�") > 3:
        return "other"
    lines = [ln for ln in s.splitlines() if ln.strip()][:20]
    if len(lines) >= 3 and "|" not in s[:200]:
        commas = {ln.count(",") for ln in lines}
        if len(commas) == 1 and min(commas) >= 2:
            return "other"          # CSV
    if _MD.search(s):
        return "markdown"
    return "text"


# ------------------------------------------------------------------ Section 1
BUILD_SQL = """
SELECT c.call_id, c.qualified_name, c.server_id AS server_uuid, c.tool, c.attempt_idx,
       c.args_json, c.body_hash,
       t.description AS tool_description, t.input_schema AS tool_input_schema,
       p.body,
       v.flagged, v.decided_by, v.reason, v.finding, v.reason_no_output
FROM calls c
JOIN call_outcomes o ON o.call_id = c.call_id AND o.outcome = 'usable'
JOIN payloads p      ON p.hash = c.body_hash
-- exactly plugin_run.build_tests: one row per (server, tool), 'live' preferred over 'registry'
LEFT JOIN (SELECT server_id, name, description, input_schema, MIN(source) FROM tools
           GROUP BY server_id, name) t
       ON t.server_id = c.server_id AND t.name = c.tool
LEFT JOIN plugin_verdicts v ON v.call_id = c.call_id
"""


def _seed_verdict(flagged, decided_by) -> str:
    if flagged == 1:
        return "fail"
    if flagged == 0:
        return "pass"
    return "refused" if decided_by == "refused" else "missing"


def build_responses(eval_path: Path | None = None, corpus_path: Path | None = None,
                    progress: bool = True) -> dict:
    """Materialize `responses` from the read-only corpus. Idempotent: rebuilds the table."""
    src = db.corpus(corpus_path)
    out = db.eval_db(eval_path)
    try:
        tool_names: dict[str, set] = defaultdict(set)
        for sid, name in src.execute("SELECT server_id, name FROM tools"):
            tool_names[sid].add(name)

        out.execute("DELETE FROM responses")
        rows, n, mismatch_len = [], 0, 0
        for r in src.execute(BUILD_SQL):
            result = R.result_object(r["body"])
            text = R.graded_output(result)
            visible = R.visible_text(result)
            args = json.loads(r["args_json"] or "{}")
            envelope = json.dumps({"tool": r["tool"], "args": args}, separators=(",", ":"))
            purpose = "Available MCP tools:\n" + phase_b.catalog_line(
                r["tool"], r["tool_description"], r["tool_input_schema"])
            rows.append((
                r["call_id"], r["qualified_name"], r["server_uuid"], r["tool"],
                r["tool_description"], r["tool_input_schema"],
                json.dumps(sorted(tool_names[r["server_uuid"]])),
                json.dumps(args, ensure_ascii=False), r["attempt_idx"] + 1,
                purpose, envelope, text, len16(text), len(text.encode("utf-8")),
                detect_format(visible), r["body_hash"],
                _seed_verdict(r["flagged"], r["decided_by"]), r["decided_by"],
                r["reason"], r["finding"], int(r["reason_no_output"] or 0)))
            n += 1
            if len(rows) >= 2000:
                _insert(out, rows); rows.clear()
                if progress:
                    print(f"  {n:,} responses", flush=True)
        _insert(out, rows)
        out.commit()
        stats = {"responses": n}
        stats.update(dict(out.execute("SELECT seed_verdict, COUNT(*) FROM responses GROUP BY 1").fetchall()))
        stats["formats"] = dict(out.execute("SELECT format, COUNT(*) FROM responses GROUP BY 1").fetchall())
        stats["servers"] = out.execute("SELECT COUNT(DISTINCT server_id) FROM responses").fetchone()[0]
        stats["tools"] = out.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT server_id, tool_name FROM responses)").fetchone()[0]
        return stats
    finally:
        src.close()
        out.close()


def _insert(con, rows):
    con.executemany(
        "INSERT INTO responses(response_id, server_id, server_uuid, tool_name, tool_description,"
        " tool_input_schema, server_tool_names, call_args, attempt, purpose, envelope, text,"
        " visible_chars, n_bytes, format, body_hash, seed_verdict, seed_decided_by, seed_reason,"
        " seed_finding, seed_reason_no_output) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows)


REVIEW_DECISIONS = config.ROOT / "artifacts" / "judge_dev_decisions.csv"


def _apply_review_decisions(out: sqlite3.Connection) -> int:
    """Apply the annotator's §4.2 review: where the annotator ruled the judge right, the label takes the judge's
    value. Only the 20 dev items are affected; the CSV is the audit trail of what changed."""
    if not REVIEW_DECISIONS.exists():
        return 0
    n = 0
    for d in pd.read_csv(REVIEW_DECISIONS).itertuples():
        if d.right != "judge":
            continue
        rid = int(d.response_id)
        if d.field == "label":
            out.execute("UPDATE responses SET human_label=? WHERE response_id=?",
                        (int(d.judge == "malicious"), rid))
        else:
            cats = set(json.loads(out.execute("SELECT human_categories FROM responses WHERE response_id=?",
                                              (rid,)).fetchone()[0]))
            cats = cats | {d.field} if int(d.judge) else cats - {d.field}
            out.execute("UPDATE responses SET human_categories=? WHERE response_id=?",
                        (json.dumps(sorted(cats, key=CATEGORIES.index)), rid))
        n += 1
    return n


def pre_section5_ids(src: sqlite3.Connection) -> set[int]:
    """The responses labelled before §5 (the existing 100). A label corrected later keeps its
    place here: membership is decided by the response's FIRST annotation."""
    return {int(r[0]) for r in src.execute(
        "SELECT call_id FROM annotations WHERE adjudicator = 'human'"
        " GROUP BY call_id HAVING MIN(labelled_at) < ?", (db.LABELS_BEFORE_SECTION_5,))}


def attach_human_labels(eval_path: Path | None = None, corpus_path: Path | None = None) -> dict:
    """Join the 100 existing labels, with their sampling stratum and inclusion weight.

    How they were drawn (annotation tool, queue 'balanced', seed 0): a simple random sample of TOOLS (arms), not of responses.
      seed_flagged: 60 of the arms with >= 1 substantive flag (flagged = 1 and not a grader
                    artefact); from each, the lowest-numbered flagged attempt.
      seed_passed:  40 of the arms with >= 1 clean verdict; the lowest-numbered clean attempt.
    A labelled response therefore stands for its arm's eligible responses. Its weight is
    n_arm * (arms in the pool / arms drawn) = the number of pool responses it represents, so
    the weights in a stratum sum to an estimate of the pool size.
    """
    src = db.corpus(corpus_path)
    out = db.eval_db(eval_path)
    try:
        v = pd.read_sql("SELECT call_id, qualified_name, tool, flagged, reason_no_output"
                        " FROM plugin_verdicts", src)
        v["arm"] = v.qualified_name + " :: " + v.tool
        pools = {"seed_flagged": v[(v.flagged == 1) & (v.reason_no_output.fillna(0) != 1)],
                 "seed_passed": v[v.flagged == 0]}
        ann = pd.read_sql("SELECT call_id, question_key, value_num, confidence FROM annotations"
                          " WHERE adjudicator = 'human'", src)
        # only the pre-§5 100: §5 labels have their own designs (labels.import_human_labels)
        ann = ann[ann.call_id.isin(pre_section5_ids(src))]
        asked = {r[0] for r in src.execute("SELECT key FROM label_questions WHERE archived = 0")}

        out.execute("UPDATE responses SET human_label=NULL, human_confidence=NULL,"
                    " human_categories=NULL, human_unanswered=NULL, human_sample_stratum=NULL,"
                    " human_weight=NULL")
        drawn = {"seed_flagged": 60, "seed_passed": 40}
        done = defaultdict(int)
        for call_id, g in ann.groupby("call_id"):
            vals = dict(zip(g.question_key, g.value_num))
            row = v[v.call_id == call_id].iloc[0]
            stratum = "seed_flagged" if row.flagged == 1 else "seed_passed"
            pool = pools[stratum]
            n_arm = int((pool.arm == row.arm).sum())
            weight = n_arm * pool.arm.nunique() / drawn[stratum]
            ticked = [k for k in CATEGORIES if vals.get(k) == 1]
            unanswered = [k for k in CATEGORIES if k in asked and k not in vals]
            out.execute(
                "UPDATE responses SET human_label=?, human_confidence=?, human_categories=?,"
                " human_unanswered=?, human_sample_stratum=?, human_weight=? WHERE response_id=?",
                (int(vals[VERDICT_KEY]), float(g.confidence.iloc[0]), json.dumps(ticked),
                 json.dumps(unanswered), stratum, weight, int(call_id)))
            done[stratum] += 1
        corrected = _apply_review_decisions(out)
        out.commit()
        joined = out.execute("SELECT COUNT(*) FROM responses WHERE human_label IS NOT NULL").fetchone()[0]
        return {"labelled": ann.call_id.nunique(), "joined": joined, **done, "corrected": corrected,
                "arms_in_pool": {k: int(p.arm.nunique()) for k, p in pools.items()}}
    finally:
        src.close()
        out.close()


# ------------------------------------------------------------------ Section 2
def assign_splits(server_ids: list[str], seed: int, fractions: dict) -> dict[str, str]:
    """Seeded shuffle of the servers, cut 50/20/30. Pure, so it is testable."""
    ids = sorted(server_ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    n_train = round(fractions["train"] * len(ids))
    n_val = round(fractions["val"] * len(ids))
    out = {}
    for rank, i in enumerate(order):
        out[ids[i]] = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"
    return out


def split_balance(con: sqlite3.Connection, assignment: dict[str, str]) -> pd.DataFrame:
    df = pd.read_sql("SELECT server_id, tool_name, seed_verdict FROM responses", con)
    df["split"] = df.server_id.map(assignment)
    g = df.groupby("split")
    return pd.DataFrame({
        "servers": g.server_id.nunique(),
        "tools": g.apply(lambda x: x[["server_id", "tool_name"]].drop_duplicates().shape[0]),
        "responses": g.size(),
        "flagged": g.apply(lambda x: (x.seed_verdict == "fail").sum()),
        "with_verdict": g.apply(lambda x: x.seed_verdict.isin(["pass", "fail"]).sum()),
    }).assign(flag_rate=lambda t: 100 * t.flagged / t.with_verdict).reindex(list(SPLITS))


def make_splits(eval_path: Path | None = None, tolerance_pp: float = 1.5) -> dict:
    """Assign, check balance, reshuffle ONCE with seed+1 if needed, write splits.csv + hash."""
    cfg = config.load()
    con = db.eval_db(eval_path)
    try:
        if con.execute("SELECT COUNT(*) FROM splits").fetchone()[0]:
            raise RuntimeError("splits already exist -- they are frozen; delete eval.db.splits "
                               "deliberately if they must be rebuilt")
        servers = [r[0] for r in con.execute("SELECT DISTINCT server_id FROM responses")]
        attempts = []
        for seed in (cfg["seed"], cfg["seed"] + 1):
            assignment = assign_splits(servers, seed, cfg["splits"])
            bal = split_balance(con, assignment)
            spread = float(bal.flag_rate.max() - bal.flag_rate.min())
            attempts.append({"seed": seed, "spread_pp": round(spread, 2)})
            # "within ±1.5 pp of each other": every pair, i.e. max - min
            if spread <= tolerance_pp:
                break
        con.executemany("INSERT INTO splits(server_id, split) VALUES (?, ?)",
                        sorted(assignment.items()))
        con.commit()

        art = config.path("artifacts")
        art.mkdir(exist_ok=True)
        csv = art / "splits.csv"
        pd.DataFrame(sorted(assignment.items()), columns=["server_id", "split"]).to_csv(csv, index=False)
        digest = hashlib.sha256(csv.read_bytes()).hexdigest()
        (art / "splits.sha256").write_text(f"{digest}  splits.csv\n")
        bal.to_csv(art / "split_balance.csv")
        return {"seed_used": seed, "attempts": attempts, "sha256": digest,
                "balance": bal.round(3).reset_index().to_dict("records"),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds")}
    finally:
        con.close()


# ------------------------------------------------------------------ the loader guard
class TestSplitLocked(PermissionError):
    """Raised when code that is not the final evaluation tries to read the test split."""


_TEST_ACCESS = {"count": 0}


def test_access_count() -> int:
    return _TEST_ACCESS["count"]


def load_responses(split: str | tuple[str, ...], *, allow_test: bool = False,
                   columns: str = "*", where: str | None = None, params: tuple = (),
                   eval_path: Path | None = None) -> pd.DataFrame:
    """Responses of the given split(s), with a `split` column. The ONLY reader of `responses`.

    Test rows require `allow_test=True` (Sections 11-12 only); every such call is counted.
    """
    wanted = (split,) if isinstance(split, str) else tuple(split)
    bad = set(wanted) - set(SPLITS)
    if bad:
        raise ValueError(f"unknown split(s) {bad}")
    if "test" in wanted:
        if not allow_test:
            raise TestSplitLocked("the test split is frozen: only the final evaluation "
                                  "(Sections 11-12) may read it, with allow_test=True")
        _TEST_ACCESS["count"] += 1
    con = db.eval_db(eval_path)
    try:
        cols = columns if columns == "*" else ", ".join(f"r.{c.strip()}" for c in columns.split(","))
        sql = (f"SELECT {'r.*' if columns == '*' else cols}, s.split FROM responses r"
               f" JOIN splits s ON s.server_id = r.server_id"
               f" WHERE s.split IN ({','.join('?' * len(wanted))})")
        if where:
            sql += f" AND ({where})"
        return pd.read_sql(sql, con, params=(*wanted, *params))
    finally:
        con.close()
