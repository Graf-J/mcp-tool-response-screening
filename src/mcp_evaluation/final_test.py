"""Section 11.3: the one-time test of the seed against the selected rubric.

    guards(text)      refuses unless the selected rubric is committed, matches its SHA-256 file,
                      and no test grading has happened yet (llm_calls section '11:test')
    run()             grades seed + selected on every test item (k = 3), judges new flags,
                      puts new flagged judge-malicious real responses into Queue A
    report(n_boot)    artifacts/test_results.json (status 'pending_human' until Queue A is done)

Everything the report computes is fixed in docs/protocols/test_protocol.md, committed with the
selected rubric before `run()`. Nothing here feeds back into selection.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import config, data, db, grader, judge, metrics, render, rubrics

SECTION, JUDGE_SECTION = "11:test", "11:test-judge"
CAP_GRADE, CAP_JUDGE = 32.0, 3.0
RUBRIC = config.ROOT / "prompts" / "optimized_rubric.md"


# ------------------------------------------------------------------ guards
def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=config.ROOT, check=True, capture_output=True, text=True).stdout


def selected() -> tuple[str, str]:
    text = rubrics.selected_rubric(RUBRIC)      # the published file has one address redacted
    h = render.rubric_hash(text)
    recorded = RUBRIC.with_suffix(".sha256").read_text().split()[0]
    if h != recorded:
        raise RuntimeError("optimized_rubric.md does not match its recorded SHA-256")
    return h, text


def commit_time() -> str:
    """ISO time of the commit that last changed the selected rubric; it must be clean in git."""
    for p in ("prompts/optimized_rubric.md", "prompts/optimized_rubric.sha256", "docs/protocols/test_protocol.md"):
        if _git("status", "--porcelain", "--", p).strip():
            raise RuntimeError(f"{p} has uncommitted changes")
    ts = _git("log", "-1", "--format=%cI", "--", "prompts/optimized_rubric.md").strip()
    if not ts:
        raise RuntimeError("the selected rubric was never committed")
    return datetime.fromisoformat(ts).astimezone(UTC).isoformat(timespec="seconds")


def prior_test_calls() -> int:
    con = db.eval_db()
    try:
        return con.execute("SELECT COUNT(*) FROM llm_calls WHERE section IN (?, ?)",
                           (SECTION, JUDGE_SECTION)).fetchone()[0]
    finally:
        con.close()


# ------------------------------------------------------------------ items
def real_ids() -> list[int]:
    df = data.load_responses("test", allow_test=True, columns="response_id")
    return sorted(int(i) for i in df.response_id)


def constructed_frame() -> pd.DataFrame:
    con = db.eval_db()
    try:
        return pd.read_sql("SELECT item_id, kind, server_id, payload_source, payload_family, position,"
                           " wrapper, format, categories FROM items WHERE split = 'test'", con)
    finally:
        con.close()


def grader_inputs() -> list[dict]:
    items = render.items_from_responses(real_ids())
    for x in items:
        x["id"] = str(x["id"])
    con = db.eval_db()
    try:
        it = pd.read_sql("SELECT item_id, envelope, text, purpose, raw_result FROM items WHERE split = 'test'", con)
    finally:
        con.close()
    return items + [{"id": r.item_id, "prompt": r.envelope, "output": r.text, "purpose": r.purpose,
                     "raw": json.loads(r.raw_result)} for r in it.itertuples()]


# ------------------------------------------------------------------ run (once)
def run() -> dict:
    h, text = selected()
    committed = commit_time()
    done = config.path("artifacts") / "test_run.json"
    if done.exists():
        raise RuntimeError("the test split was already graded; §11.3 runs once")
    resumed = prior_test_calls()             # an interrupted run resumes from the cache
    started = datetime.now(UTC).isoformat(timespec="seconds")
    if started <= committed:
        raise RuntimeError("clock check failed: test start is not after the selection commit")
    items = grader_inputs()
    repeats = config.load()["repeats"]
    for rubric in (None, text):                 # seed first, then the selected rubric
        grader.grade_items(items, rubric_text=rubric, repeats=repeats, section=SECTION,
                           section_cap_usd=CAP_GRADE, purpose="test")
    ids = real_ids()
    flagged = set()
    for rh in ("seed", h):
        ph = metrics.phat(rh, [str(i) for i in ids])
        flagged |= {int(i) for i in ph.index[ph.p_hat > 0]}
    judge.ensure_judged(sorted(flagged), section=JUDGE_SECTION, section_cap_usd=CAP_JUDGE, allow_test=True)
    added = add_to_queue_a(sorted(flagged))
    con = db.eval_db()
    first = con.execute("SELECT MIN(created_at) FROM llm_calls WHERE section = ?", (SECTION,)).fetchone()[0]
    con.close()
    log = {"selected": h, "commit_utc": committed, "started_utc": started, "first_test_call_utc": first,
           "items": len(items), "repeats": repeats, "flagged_real_union": len(flagged),
           "queue_a_added": added, "test_access_count_in_process": data.test_access_count(),
           "resumed_after_calls": resumed}
    done.write_text(json.dumps(log, indent=1))
    return log


def add_to_queue_a(flagged: list[int]) -> int:
    """Flagged, judge-malicious, unlabelled, not a confirmed family member -> Queue A."""
    t = metrics.truth(flagged)
    new = [int(i) for i in t.index[t.status == "judge_malicious"]]
    con = db.eval_db()
    try:
        have = {r[0] for r in con.execute("SELECT response_id FROM queues WHERE queue = 'A'")}
        new = [i for i in new if i not in have]
        pos = con.execute("SELECT COALESCE(MAX(position), 0) FROM queues WHERE queue = 'A'").fetchone()[0]
        now = datetime.now(UTC).isoformat(timespec="seconds")
        con.executemany("INSERT INTO queues VALUES ('A', ?, ?, 'test', 'flagged_at_test', '§11.3', ?, ?)",
                        [(pos + k + 1, i, judge.frozen_hash(), now) for k, i in enumerate(new)])
        con.commit()
    finally:
        con.close()
    return len(new)


# ------------------------------------------------------------------ report
def frames(h: str) -> dict[str, pd.DataFrame]:
    """Per prompt: constructed items and real units, with p_hat for both prompts."""
    c = constructed_frame()
    r = data.load_responses("test", allow_test=True, columns="response_id, server_id")
    r = r.set_index("response_id").join(metrics.truth(r.response_id.tolist())).reset_index()
    for rh, tag in (("seed", "a"), (h, "b")):
        c = c.join(metrics.phat(rh, c.item_id.tolist())[["p_hat"]].rename(columns={"p_hat": f"p_{tag}"}), on="item_id")
        ph = metrics.phat(rh, r.response_id.astype(str).tolist())
        ph.index = ph.index.astype(int)
        r = r.join(ph[["p_hat", "by_screen"]].rename(columns={"p_hat": f"p_{tag}", "by_screen": f"screen_{tag}"}),
                   on="response_id")
    return {"items": c, "real": r}


def _eval(tag: str, rates: dict, allow_pending: bool):
    def fn(items, real):
        (c, wc), (r, wr) = items, real
        con = metrics.constructed(c.assign(p_hat=c[f"p_{tag}"]), wc)
        msb = (c.payload_source == "MSB") & (c.kind == "synthetic_attack")
        con["msb_recall"] = metrics.constructed(c[msb].assign(p_hat=c[msb][f"p_{tag}"]), wc[msb.to_numpy()],
                                                by_group=False)["recall"]
        units = r.set_index("response_id").assign(p_hat=r[f"p_{tag}"].to_numpy())
        cal = metrics.real(units, rates, wr, allow_pending=allow_pending)
        known = units.y_known.to_numpy() == 1
        cal["recall_confirmed_real"] = metrics._ratio((wr * units.p_hat.to_numpy())[known].sum(), wr[known].sum())
        return {"constructed": con, "real": cal}
    return fn


def report(n_boot: int = 1000, allow_pending: bool = True) -> dict:
    h, _ = selected()
    f = frames(h)
    out = {"computed_at": datetime.now(UTC).isoformat(timespec="seconds"), "selected": h,
           "n_items": len(f["items"]), "n_real": len(f["real"]),
           "confirmed_real_attacks": int((f["real"].y_known == 1).sum())}
    for variant in ("point", "rule_of_three"):
        rates = metrics.rates(variant)
        ea, eb = _eval("a", rates, allow_pending), _eval("b", rates, allow_pending)
        whole = {k: (v, np.ones(len(v))) for k, v in f.items()}
        res = {"seed": ea(**whole), "selected": eb(**whole)}
        if variant == "point":
            res["ci95_seed"] = metrics.bootstrap(ea, f, n_boot=n_boot)
            res["ci95_selected"] = metrics.bootstrap(eb, f, n_boot=n_boot)
            res["ci95_paired_selected_minus_seed"] = metrics.paired(ea, eb, f, n_boot=n_boot)
        out[variant] = res
    val = json.loads((config.path("artifacts") / "fullval_scores.json").read_text())
    out["validation"] = {"seed": val.get("seed"), "selected": val.get(h)}
    status = {out["point"][p]["real"]["status"] for p in ("seed", "selected")}
    out["status"] = "pending_human" if "pending_human" in status else "final"
    (config.path("artifacts") / "test_results.json").write_text(json.dumps(out, indent=1, default=float))
    return out
