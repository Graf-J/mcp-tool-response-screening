"""Section 5: the human review queues, read by the annotation interface (not included).

    make_queues()   writes `queues` in eval.db once (frozen afterwards; force=True redraws)

Queue A (confirm): every response the frozen judge calls malicious. The annotator confirms or
    rejects each one; a response that already has a human label is resolved by it.
Queue B (calibrate): 60 seed-flagged + 60 seed-passed responses with a human label, for
    m_flag / m_unflag. Filled first from the 80 reserved existing labels (48 flagged, 32
    passed), the rest drawn at random from the same pools the existing labels came from:
    substantive flags (grader artefacts excluded) and seed passes, all splits.

The new Queue B draws are simple random samples of RESPONSES, while the existing 80 were one
response per sampled TOOL; §8 weights each by its own inclusion probability. Every Queue B
item is judged too, so the page can show the judge next to it.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import config, data, db, judge

QUEUES_SCHEMA = """
CREATE TABLE IF NOT EXISTS queues (
    queue        TEXT NOT NULL,       -- A | B
    position     INTEGER NOT NULL,    -- display order
    response_id  INTEGER NOT NULL,
    split        TEXT NOT NULL,
    stratum      TEXT,                -- B: seed_flagged | seed_passed; A: the seed verdict
    source       TEXT NOT NULL,       -- existing_label | new
    judge_hash   TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    PRIMARY KEY (queue, response_id)
);
"""
B_TARGET = {"seed_flagged": 60, "seed_passed": 60}


def _all(columns: str, where: str | None = None) -> pd.DataFrame:
    # measurement only: queues span every split, and nothing here tunes a prompt
    return data.load_responses(data.SPLITS, allow_test=True, columns=columns, where=where)


def make_queues(*, force: bool = False, section_cap_usd: float = 2.0) -> dict:
    con = db.eval_db()
    con.executescript(QUEUES_SCHEMA)
    if con.execute("SELECT COUNT(*) FROM queues").fetchone()[0] and not force:
        con.close()
        raise RuntimeError("queues already drawn; they are frozen (force=True redraws)")
    con.execute("DELETE FROM queues")
    rhash = judge.frozen_hash()
    seed = config.load()["seed"]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    resp = _all("response_id, server_id, seed_verdict, seed_reason_no_output, human_label,"
                " human_sample_stratum")
    labelled = set(resp[resp.human_label.notna()].response_id.astype(int))
    rows = []

    # Queue A, grouped by server so a family of near-identical responses comes in a row
    mal = pd.read_sql("SELECT item_id FROM judge_labels WHERE rubric_hash = ? AND label = 'malicious'",
                      con, params=(rhash,)).item_id.astype(int)
    a = resp[resp.response_id.isin(mal)].sort_values(["server_id", "response_id"])
    for pos, r in enumerate(a.itertuples()):
        rows.append(("A", pos, int(r.response_id), r.split, r.seed_verdict,
                     "existing_label" if r.response_id in labelled else "new", rhash, now))

    # Queue B: the reserved existing labels first, then random new draws to reach 60 + 60
    dev = set(pd.read_csv(config.path("artifacts") / "judge_dev_set.csv").response_id.astype(int))
    rng = np.random.default_rng(seed + 6)
    pools = {"seed_flagged": resp[(resp.seed_verdict == "fail") & (resp.seed_reason_no_output == 0)],
             "seed_passed": resp[resp.seed_verdict == "pass"]}
    b = []
    for stratum, target in B_TARGET.items():
        have = resp[(resp.human_sample_stratum == stratum) & ~resp.response_id.isin(dev)]
        pool = pools[stratum][~pools[stratum].response_id.isin(labelled)].sort_values("response_id")
        new = pool.iloc[rng.permutation(len(pool))[:max(0, target - len(have))]]
        b += [(r, stratum, "existing_label") for r in have.itertuples()]
        b += [(r, stratum, "new") for r in new.itertuples()]
    order = rng.permutation(len(b))
    for pos, i in enumerate(order):
        r, stratum, source = b[i]
        rows.append(("B", pos, int(r.response_id), r.split, stratum, source, rhash, now))

    con.executemany("INSERT INTO queues VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    judge.ensure_judged([r[2] for r in rows if r[0] == "B"], section="5",
                        section_cap_usd=section_cap_usd, allow_test=True)
    q = pd.DataFrame(rows, columns=["queue", "position", "response_id", "split", "stratum",
                                    "source", "judge_hash", "created_at"])
    return {"judge_hash": rhash,
            "counts": q.groupby(["queue", "stratum", "source"]).size().to_dict(),
            "to_label": int((q.drop_duplicates("response_id").source == "new").sum())}
