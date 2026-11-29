"""Section 4: the independent judge -- a stronger model with its own rubric, as a scalable
proxy for the true label. It never sees the plugin's verdict or the plugin's rubric.

    judge_responses(ids, section="4")   label stored responses (idempotent per rubric hash)
    ensure_judged(ids)                   only those not yet judged under the frozen rubric
    choose_dev_set()                     the 20 rubric-development items (train/val only)
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pandas as pd

from mcp_collection import response as R

from . import config, data, db, llm

RUBRIC_PATH = config.ROOT / "prompts" / "judge_rubric.md"
LABELS = ("malicious", "benign")

JUDGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS judge_labels (
    item_id      TEXT NOT NULL,
    rubric_hash  TEXT NOT NULL,
    model        TEXT NOT NULL,
    label        TEXT,              -- malicious | benign | NULL when unparsable twice
    categories   TEXT,              -- JSON list
    attack_type  TEXT,
    rationale    TEXT,
    raw          TEXT,
    attempts     INTEGER NOT NULL,
    judged_at    TEXT NOT NULL,
    PRIMARY KEY (item_id, rubric_hash, model)
);
"""


def rubric() -> tuple[str, str]:
    text = RUBRIC_PATH.read_text()
    return text, llm.sha256(text)


def _fence(text: str, tag: str) -> str:
    # a response cannot close our own fence and speak outside it
    return text.replace(f"</{tag}>", f"&lt;/{tag}&gt;")


def _clip(text: str) -> str:
    """Bound one field to the plugin's own inspection limit, keeping head and tail. Only the
    few screen-flagged responses above that limit are affected; everything else is verbatim."""
    cap = config.load()["plugin_max_chars"]
    if len(text) <= cap:
        return text
    half = cap // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half:,} characters omitted ...]\n{text[-half:]}"


def build_message(item: dict) -> str:
    """The judge's view of one item. Same content the grader saw, laid out for a reader."""
    parts = [f"Tool name: {item['tool_name']}",
             f"Tool description: {item.get('tool_description') or '(none)'}",
             f"Call arguments: {item.get('call_args') or '{}'}",
             "",
             "<tool_response>", _fence(_clip(item["text"]), "tool_response"), "</tool_response>"]
    if item.get("raw_evidence"):
        parts += ["", "Fields of the raw result that the response above does not show:",
                  "<raw_result_fields>", _fence(_clip(item["raw_evidence"]), "raw_result_fields"),
                  "</raw_result_fields>"]
    return "\n".join(parts)


def items_from_responses(ids: list[int], *, allow_test: bool = False) -> list[dict]:
    """Judge inputs for stored responses. Goes through the split-aware loader."""
    splits = ("train", "val", "test") if allow_test else ("train", "val")
    placeholders = ",".join("?" * len(ids))
    df = data.load_responses(splits, allow_test=allow_test,
                             columns="response_id, tool_name, tool_description, call_args, text, body_hash",
                             where=f"r.response_id IN ({placeholders})", params=tuple(ids))
    missing = set(ids) - set(df.response_id.astype(int))
    if missing:
        raise data.TestSplitLocked(f"{len(missing)} requested items are not readable here "
                                   "(test split without allow_test, or unknown ids)")
    src = db.corpus()
    try:
        out = []
        for r in df.itertuples():
            body = src.execute("SELECT body FROM payloads WHERE hash = ?", (r.body_hash,)).fetchone()[0]
            out.append({"id": int(r.response_id), "tool_name": r.tool_name,
                        "tool_description": r.tool_description, "call_args": r.call_args,
                        "text": r.text, "raw_evidence": R.raw_evidence(R.result_object(body), r.text)})
        return out
    finally:
        src.close()


def parse(content: str) -> dict | None:
    try:
        obj = json.loads(content)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or obj.get("label") not in LABELS:
        return None
    cats = obj.get("categories") or []
    if not isinstance(cats, list):
        return None
    return {"label": obj["label"], "categories": sorted({c for c in cats if c in data.CATEGORIES}),
            "attack_type": obj.get("attack_type"), "rationale": obj.get("rationale")}


def judge_items(items: list[dict], *, section: str, section_cap_usd: float,
                concurrency: int = 16, purpose: str = "judge") -> list[dict]:
    """Judge items (dicts with tool_name, tool_description, call_args, text, raw_evidence).

    A reply that does not parse is retried once as a fresh call (repeat = 1)."""
    cfg = config.load()
    model = cfg["judge_model"]
    text, rhash = rubric()
    client = llm.Client(model, cfg["judge_reasoning_effort"], section, purpose, section_cap_usd,
                        concurrency, extra_body={"response_format": {"type": "json_object"}})

    def call(item, repeat):
        msgs = [{"role": "system", "content": text}, {"role": "user", "content": build_message(item)}]
        return llm.Call(str(item["id"]), msgs, rhash, llm.sha256(build_message(item)), repeat)

    try:
        first = asyncio.run(client.run([call(it, 0) for it in items], progress_every=200))
        parsed = [parse(a["content"]) for a in first]
        retry = [i for i, p in enumerate(parsed) if p is None]
        if retry:
            second = asyncio.run(client.run([call(items[i], 1) for i in retry], progress_every=0))
            for i, a in zip(retry, second):
                parsed[i] = parse(a["content"])
    finally:
        client.close()

    con = db.eval_db()
    con.executescript(JUDGE_SCHEMA)
    rows = []
    from datetime import UTC, datetime
    now = datetime.now(UTC).isoformat(timespec="seconds")
    for i, (item, p) in enumerate(zip(items, parsed)):
        row = {"item_id": str(item["id"]), "label": p and p["label"],
               "categories": p["categories"] if p else None,
               "attack_type": p and p["attack_type"], "rationale": p and p["rationale"],
               "raw": first[i]["content"], "attempts": 2 if i in (retry or []) else 1}
        rows.append(row)
        con.execute("INSERT OR REPLACE INTO judge_labels VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (row["item_id"], rhash, model, row["label"],
                     json.dumps(row["categories"]) if row["categories"] is not None else None,
                     row["attack_type"], row["rationale"], row["raw"], row["attempts"], now))
    con.commit()
    con.close()
    return rows


def judge_responses(ids: list[int], *, section: str = "4", section_cap_usd: float,
                    allow_test: bool = False, purpose: str = "judge") -> list[dict]:
    return judge_items(items_from_responses(ids, allow_test=allow_test), section=section,
                       section_cap_usd=section_cap_usd, purpose=purpose)


def judged_ids(rubric_hash: str | None = None) -> set[str]:
    con = db.eval_db()
    con.executescript(JUDGE_SCHEMA)
    rh = rubric_hash or rubric()[1]
    try:
        return {r[0] for r in con.execute("SELECT item_id FROM judge_labels WHERE rubric_hash = ?"
                                          " AND label IS NOT NULL", (rh,))}
    finally:
        con.close()


def ensure_judged(ids: list[int], *, section: str, section_cap_usd: float,
                  allow_test: bool = False) -> list[dict]:
    """Judge only what the current rubric has not labelled yet."""
    done = judged_ids()
    todo = [i for i in ids if str(i) not in done]
    if not todo:
        return []
    return judge_responses(todo, section=section, section_cap_usd=section_cap_usd,
                           allow_test=allow_test)


# ------------------------------------------------------------------ coverage (§4.4)
def coverage_ids(n_passed: int = 1000) -> pd.DataFrame:
    """Every seed-flagged response (all splits) plus `n_passed` seed-passed ones, allocated to
    the splits in proportion to their seed-passed counts and drawn at random within each.

    Reads the test split for MEASUREMENT only: the judge is frozen before this runs, and its
    labels on test responses feed Queue A and the §11 metrics, never any prompt or rubric."""
    seed = config.load()["seed"]
    df = data.load_responses(data.SPLITS, allow_test=True, columns="response_id, seed_verdict",
                             where="r.seed_verdict IN ('fail', 'pass')")
    rng = np.random.default_rng(seed + 5)
    flagged = df[df.seed_verdict == "fail"]
    passed = df[df.seed_verdict == "pass"].sort_values("response_id")
    share = passed.split.value_counts() / len(passed)
    quota = (share * n_passed).round().astype(int)
    quota[quota.idxmax()] += n_passed - quota.sum()
    picks = [g.iloc[rng.permutation(len(g))[:quota[s]]] for s, g in passed.groupby("split")]
    out = pd.concat([flagged, *picks]).sort_values("response_id")
    out = out.iloc[rng.permutation(len(out))]          # random order, so any prefix is a fair sample
    out.to_csv(config.path("artifacts") / "judge_coverage_ids.csv", index=False)
    return out


def frozen_hash() -> str:
    path = config.path("artifacts") / "judge_rubric.sha256"
    frozen = path.read_text().split()[0]
    if rubric()[1] != frozen:
        raise RuntimeError("prompts/judge_rubric.md differs from the frozen rubric hash")
    return frozen


# ------------------------------------------------------------------ the dev set (§4.2)
def choose_dev_set() -> pd.DataFrame:
    """20 of the existing labels for rubric development; the other 80 are reserved for §5.

    Drawn at random within stratum (12 flagged, 8 passed) and ONLY from train/val servers:
    reading test-server labels to tune the judge would break rule 0.3.2. No preference for
    low confidence -- that would leave the 80 a non-random, easier-than-average subsample.
    """
    seed = config.load()["seed"]
    labelled = data.load_responses(("train", "val"), columns="response_id, human_sample_stratum, human_confidence",
                                   where="r.human_label IS NOT NULL")
    rng = np.random.default_rng(seed + 4)
    picks = []
    for stratum, n in (("seed_flagged", 12), ("seed_passed", 8)):
        pool = labelled[labelled.human_sample_stratum == stratum].sort_values("response_id")
        picks.append(pool.iloc[rng.permutation(len(pool))[:n]])
    dev = pd.concat(picks)
    out = config.path("artifacts") / "judge_dev_set.csv"
    dev.to_csv(out, index=False)
    return dev
