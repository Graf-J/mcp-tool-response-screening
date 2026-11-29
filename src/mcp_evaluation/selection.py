"""Section 11.1-11.2: memorization check and the pre-registered selection rule.

    candidates()          every candidate of the three pre-registered runs (smoke run excluded)
    memorization(text)    train names / 8-grams a candidate contains (§11.1)
    score_full_val(...)   the candidates' metrics on the FULL validation pool (k = 3)
    select()              applies docs/protocols/selection_rule.md; writes prompts/optimized_rubric.md

Names count when identifier-like (contain _ - . a digit or an inner capital, or are a full
server id), matched as whole words, case-insensitive: plain words such as "search" are tool
names too, and would otherwise exclude every rubric. 8-grams that the seed rubric itself
contains are not memorization.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import baseline, config, data, db, metrics, optimize, render

RUNS = ("run0", "run1", "run2", "run0_wpos2", "run1_wpos2", "run2_wpos2")
SEED_REF = {"recall": 0.788, "twin_gap": 0.624}          # selection_rule.md
RECALL_FLOOR = 0.90


def candidates() -> pd.DataFrame:
    rows = []
    for run in RUNS:
        path = config.path("artifacts") / "gepa_runs" / run / "candidates.jsonl"
        if path.exists():
            rows += [json.loads(line) for line in path.read_text().splitlines()]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ §11.1
def _identifier_like(name: str) -> bool:
    return bool(re.search(r"[_\-.\d]|[a-z][A-Z]", name)) and len(name) >= 4


def train_names() -> set[str]:
    df = data.load_responses("train", columns="server_id, tool_name, server_tool_names")
    names = set(df.server_id)
    for s in df.server_id.unique():
        names |= {p for p in s.split("/") if _identifier_like(p)}
    names |= {t for t in df.tool_name.unique() if _identifier_like(t)}
    for lst in df.server_tool_names.unique():
        names |= {t for t in json.loads(lst) if _identifier_like(t)}
    return names


def _grams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = " ".join(text.lower().split()).split(" ")
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def train_grams() -> set[tuple[str, ...]]:
    """8-grams of every train-pool text (payloads, real responses, constructed items)."""
    con = db.eval_db()
    try:
        pl = pd.read_sql("SELECT text FROM payloads WHERE split = 'train'", con).text
    finally:
        con.close()
    items = baseline.grader_items(baseline.pool("train"))
    grams = set()
    for t in [*pl, *(x["output"] for x in items)]:
        grams |= _grams(t)
    return grams - _grams(optimize.SEED_PATH.read_text())


def memorization(text: str, names: set[str], grams: set) -> dict:
    hits = sorted(n for n in names if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text, re.I))
    g = sorted(" ".join(x) for x in (_grams(text) & grams))
    return {"names": hits, "grams": g, "excluded": bool(hits or g)}


# ------------------------------------------------------------------ §11.2
def score_full_val(rubrics: dict[str, str], *, section: str = "11:fullval", cap_usd: float = 25.0) -> dict:
    """Grade the full validation pool (k = 3) for each rubric; cached grades are reused."""
    items = baseline.grader_items(baseline.pool("val"))
    from . import grader
    out = {}
    for h, text in rubrics.items():
        grader.grade_items(items, rubric_text=None if h == "seed" else text, repeats=3,
                           section=section, section_cap_usd=cap_usd, purpose="fullval")
        f = baseline.pool_frame("val", h)
        out[h] = baseline.evaluate_pool(f)
    return out


def select(full: dict[str, dict], cands: pd.DataFrame, excluded: set[str]) -> dict:
    """The rule of docs/protocols/selection_rule.md over candidates with full-validation metrics."""
    rows = []
    for h, m in full.items():
        if h == "seed" or h in excluded:
            continue
        text = cands[cands.hash == h].rubric.iloc[0]
        rows.append({"hash": h, "recall": m["recall"], "twin_gap": m["twin_gap"],
                     "benign_fpr": m["benign_fpr"], "length": len(text)})
    df = pd.DataFrame(rows)
    branch = None
    for name, floor in (("primary", RECALL_FLOOR), ("fallback", SEED_REF["recall"])):
        keep = df[(df.recall >= floor) & (df.twin_gap >= SEED_REF["twin_gap"])] if len(df) else df
        if len(keep):
            branch = name
            break
    if branch is None:
        return {"branch": None, "selected": None, "considered": len(df)}
    keep = keep.assign(fpr3=keep.benign_fpr.round(3)).sort_values(["fpr3", "length"])
    return {"branch": branch, "selected": keep.iloc[0].hash, "considered": len(df),
            "qualifying": keep.drop(columns="fpr3").to_dict("records")}


def write_selected(h: str, cands: pd.DataFrame) -> Path:
    text = cands[cands.hash == h].rubric.iloc[0]
    assert render.rubric_hash(text) == h
    path = config.ROOT / "prompts" / "optimized_rubric.md"
    path.write_text(text)
    (path.with_suffix(".sha256")).write_text(f"{h}  optimized_rubric.md\n")
    return path
