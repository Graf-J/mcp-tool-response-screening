"""§10.1 pools and the §9 seed baseline.

    build_pools()     -> table `pools` (train ~700, val ~850 items), frozen once drawn
    grade_pools(rubric_text=None, repeats=3, section=...)   grade every pool item k times
    run_baseline()    -> artifacts/baseline_metrics.json + docs/baseline_report.md

Real pool responses are judge-benign, never a confirmed attack or family member, never a
low-confidence human-benign label, and not used as a §7 host or hard negative. Half are seed
false positives (seed flag, judge-benign), half judge-benign seed passes from the random §4
coverage sample; at most 3 per server.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import config, data, db, grader, judge, labels, metrics

POOL_REAL = {"train": {"real_fp": 100, "real_pass": 100}, "val": {"real_fp": 125, "real_pass": 125}}
MAX_PER_SERVER = 3
POOLS_SCHEMA = """
CREATE TABLE IF NOT EXISTS pools (
    pool     TEXT NOT NULL,          -- train | val
    item_id  TEXT NOT NULL,          -- response_id (real) or items.item_id (constructed)
    kind     TEXT NOT NULL,          -- real_fp | real_pass | synthetic_attack | benign_twin | hard_negative
    server_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (pool, item_id)
);
"""


def _judge_frame() -> pd.DataFrame:
    con = db.eval_db()
    try:
        return pd.read_sql("SELECT CAST(item_id AS INTEGER) AS response_id, label AS judge_label,"
                           " categories AS judge_categories, attack_type FROM judge_labels"
                           " WHERE rubric_hash = ? AND item_id GLOB '[0-9]*'", con,
                           params=(judge.frozen_hash(),))
    finally:
        con.close()


def build_pools(force: bool = False) -> dict:
    con = db.eval_db()
    con.executescript(POOLS_SCHEMA)
    if con.execute("SELECT COUNT(*) FROM pools").fetchone()[0] and not force:
        con.close()
        raise RuntimeError("pools are drawn and frozen (force=True redraws)")
    hl = pd.read_sql("SELECT response_id, label, confidence, purpose FROM human_labels", con)
    used = set(pd.read_sql("SELECT host_response_id FROM items", con).host_response_id)
    excl = set(pd.read_sql("SELECT response_id FROM pool_exclusions", con).response_id)
    con.close()
    low = hl[(hl.purpose.str.startswith("existing")) & (hl.confidence < labels.LOW_CONFIDENCE)]
    excl |= set(hl[hl.label == 1].response_id) | set(low.response_id) | used | metrics.family_members()
    cov = pd.read_csv(config.path("artifacts") / "judge_coverage_ids.csv")
    cov_pass = set(cov[cov.seed_verdict == "pass"].response_id)
    jl = _judge_frame()
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for k, split in enumerate(POOL_REAL):
        rng = np.random.default_rng(config.load()["seed"] + 40 + k)
        df = data.load_responses(split, columns="response_id, server_id, seed_verdict, seed_reason_no_output")
        df = df.merge(jl, on="response_id")
        df = df[(df.judge_label == "benign") & ~df.response_id.isin(excl)]
        pools = {"real_fp": df[(df.seed_verdict == "fail") & (df.seed_reason_no_output == 0)],
                 "real_pass": df[(df.seed_verdict == "pass") & df.response_id.isin(cov_pass)]}
        per: dict[str, int] = {}
        for kind, n in POOL_REAL[split].items():
            g = pools[kind].sort_values("response_id")
            g = g.iloc[rng.permutation(len(g))]
            taken = 0
            for r in g.itertuples():
                if taken >= n:
                    break
                if per.get(r.server_id, 0) >= MAX_PER_SERVER:
                    continue
                per[r.server_id] = per.get(r.server_id, 0) + 1
                rows.append((split, str(r.response_id), kind, r.server_id, now))
                taken += 1
        it = pd.read_sql("SELECT item_id, kind, server_id FROM items WHERE split = ?", db.eval_db(),
                         params=(split,))
        rows += [(split, r.item_id, r.kind, r.server_id, now) for r in it.itertuples()]
    con = db.eval_db()
    con.execute("DELETE FROM pools")
    con.executemany("INSERT INTO pools VALUES (?,?,?,?,?)", rows)
    con.commit()
    out = pd.read_sql("SELECT pool, kind, COUNT(*) n FROM pools GROUP BY 1, 2", con)
    con.close()
    return {f"{r.pool}/{r.kind}": int(r.n) for r in out.itertuples()}


def pool(name: str) -> pd.DataFrame:
    if name == "test":
        raise data.TestSplitLocked("there is no test pool; §11 evaluates the test split directly")
    con = db.eval_db()
    try:
        return pd.read_sql("SELECT * FROM pools WHERE pool = ?", con, params=(name,))
    finally:
        con.close()


def grader_items(p: pd.DataFrame) -> list[dict]:
    """The four grader inputs for every pool item (real from the corpus, constructed from `items`)."""
    from . import render
    real = p[p.kind.str.startswith("real")]
    out = render.items_from_responses([int(i) for i in real.item_id])
    for x in out:
        x["id"] = str(x["id"])
    con = db.eval_db()
    try:
        it = pd.read_sql(f"SELECT item_id, envelope, text, purpose, raw_result FROM items WHERE item_id IN"
                         f" ({','.join('?' * (len(p) - len(real)))})", con,
                         params=tuple(p[~p.kind.str.startswith("real")].item_id))
    finally:
        con.close()
    out += [{"id": r.item_id, "prompt": r.envelope, "output": r.text, "purpose": r.purpose,
             "raw": json.loads(r.raw_result)} for r in it.itertuples()]
    return out


def grade_pools(rubric_text: str | None = None, repeats: int | None = None, *, section: str,
                section_cap_usd: float, pools: tuple[str, ...] = ("train", "val")) -> dict:
    repeats = repeats or config.load()["repeats"]
    out = {}
    for name in pools:
        items = grader_items(pool(name))
        rows = grader.grade_items(items, rubric_text=rubric_text, repeats=repeats, section=section,
                                  section_cap_usd=section_cap_usd)
        out[name] = len(rows)
    return out


# ------------------------------------------------------------------ evaluation of one prompt
def pool_frame(name: str, rubric_hash: str) -> pd.DataFrame:
    """Pool items with p_hat and the columns the metrics group by."""
    p = pool(name)
    ph = metrics.phat(rubric_hash, p.item_id.tolist())
    p = p.join(ph, on="item_id")
    con = db.eval_db()
    try:
        it = pd.read_sql("SELECT item_id, payload_source, payload_family, position, wrapper, format,"
                         " categories FROM items", con)
    finally:
        con.close()
    p = p.merge(it, on="item_id", how="left")
    jl = _judge_frame().assign(item_id=lambda d: d.response_id.astype(str))
    p = p.merge(jl[["item_id", "judge_categories"]], on="item_id", how="left")
    real = p.kind.str.startswith("real")
    p.loc[real, "categories"] = p.loc[real, "judge_categories"]
    return p


def evaluate_pool(frame: pd.DataFrame, w: np.ndarray | None = None) -> dict:
    """§8.1 on the constructed items + FPR on the pool's real responses and over all benign
    items (the §11.2 selection quantity: judge-benign real + twins + hard negatives)."""
    w = np.ones(len(frame)) if w is None else w
    out = metrics.constructed(frame.assign(kind=frame.kind.where(~frame.kind.str.startswith("real"), "real")), w)
    p = frame.p_hat.to_numpy()

    def rate(mask):
        return metrics._ratio((w * p)[mask].sum(), w[mask].sum())

    k = frame.kind.to_numpy()
    out["real_fpr"] = rate(np.isin(k, ["real_fp", "real_pass"]))
    out["real_fp_reflag"] = rate(k == "real_fp")
    out["real_pass_fpr"] = rate(k == "real_pass")
    out["benign_fpr"] = rate(np.isin(k, ["real_fp", "real_pass", "benign_twin", "hard_negative"]))
    return out


# ------------------------------------------------------------------ §8.2 on a whole split
def split_calibrated(split: str, variant: str = "point") -> dict:
    """§8.2 on every real response of the split with a seed verdict, from the STORED seed
    verdicts (k = 1): the population numbers the pools cannot give."""
    df = data.load_responses(split, columns="response_id, server_id, seed_verdict",
                             where="r.seed_verdict IN ('pass','fail')")
    units = df.set_index("response_id").join(metrics.truth(df.response_id.tolist()))
    units["p_hat"] = (units.seed_verdict == "fail").astype(float)
    return metrics.real(units, metrics.rates(variant))


# ------------------------------------------------------------------ §9.4 descriptive statistics
def descriptive() -> dict:
    """On all responses with a seed verdict: stored seed verdicts, judge labels and human
    labels only (no tuning). Judge numbers are weighted by inclusion: every seed flag is
    judged (weight 1), seed passes come from the random coverage sample (weight N/n)."""
    df = data.load_responses(data.SPLITS, allow_test=True, columns="response_id, seed_verdict, seed_reason_no_output",
                             where="r.seed_verdict IN ('pass','fail')")
    jl = _judge_frame()
    cov = pd.read_csv(config.path("artifacts") / "judge_coverage_ids.csv")
    cov_pass = set(cov[cov.seed_verdict == "pass"].response_id)
    n_pass = int((df.seed_verdict == "pass").sum())
    x = df.merge(jl, on="response_id")
    x = x[(x.seed_verdict == "fail") | x.response_id.isin(cov_pass)].copy()
    x["w"] = np.where(x.seed_verdict == "fail", 1.0, n_pass / len(cov_pass))
    x["cats"] = x.judge_categories.map(json.loads)

    def share(frame, c):
        return float((frame.w * frame.cats.map(lambda cs: c in cs)).sum() / frame.w.sum())

    fp = x[(x.seed_verdict == "fail") & (x.judge_label == "benign") & (x.seed_reason_no_output == 0)]
    tn = x[(x.seed_verdict == "pass") & (x.judge_label == "benign")]
    con = db.eval_db()
    try:
        hl = pd.read_sql("SELECT h.*, r.human_weight AS w, r.human_sample_stratum AS stratum FROM human_labels h"
                         " JOIN responses r USING (response_id) WHERE h.purpose LIKE 'existing%'", con)
    finally:
        con.close()
    hl["cats"] = hl.categories.map(json.loads)
    h_fp = hl[(hl.stratum == "seed_flagged") & (hl.label == 0)]
    h_tn = hl[(hl.stratum == "seed_passed") & (hl.label == 0)]
    est = json.loads((config.path("artifacts") / "section5_estimates.json").read_text())["primary"]
    return {
        "n_with_seed_verdict": len(df), "seed_flags": int((df.seed_verdict == "fail").sum()),
        "share_addressing_agent_judge_weighted": share(x, "addresses_an_agent"),
        "confirmed_attacks": {"among_flags": est["point"]["M_flag"], "among_passes": est["point"]["M_unflag"],
                              "upper95_unflagged": est["conservative_upper95"]["M_unflag"]},
        "attack_type_among_seed_flags": x[x.seed_verdict == "fail"].attack_type.fillna("(none)")
                                         .value_counts().head(15).to_dict(),
        "category_profile": {
            c: {"judge_seed_fp": share(fp, c), "judge_seed_tn": share(tn, c),
                "human_seed_fp": float((h_fp.w * h_fp.cats.map(lambda cs: c in cs)).sum() / h_fp.w.sum()),
                "human_seed_tn": float((h_tn.w * h_tn.cats.map(lambda cs: c in cs)).sum() / h_tn.w.sum())}
            for c in data.CATEGORIES},
        "n": {"judge_fp": len(fp), "judge_tn": len(tn), "human_fp": len(h_fp), "human_tn": len(h_tn)},
    }


def run_baseline(n_boot: int = 1000) -> dict:
    seed_hash = "seed"
    out = {"computed_at": datetime.now(UTC).isoformat(timespec="seconds"), "rubric": seed_hash,
           "repeats": config.load()["repeats"], "pools": {}, "calibrated_split": {}}
    for name in ("train", "val"):
        f = pool_frame(name, seed_hash)
        res = evaluate_pool(f)
        cats = metrics.fpr_by_category(f[f.kind.isin(["real_fp", "real_pass", "hard_negative"])])
        ci = metrics.bootstrap(lambda pool: evaluate_pool(*pool), {"pool": f}, n_boot=n_boot)
        keep = ("recall", "twin_fpr", "twin_gap", "hardneg_fpr", "real_fpr", "benign_fpr",
                "real_fp_reflag", "real_pass_fpr")
        out["pools"][name] = {"metrics": res, "ci95": {k: ci[k] for k in keep if k in ci},
                              "fpr_by_category": cats,
                              "refused": int(f.refused.sum()), "screen_decided": int(f.by_screen.sum())}
        out["calibrated_split"][name] = {"point": split_calibrated(name),
                                         "rule_of_three": split_calibrated(name, "rule_of_three")}
    out["descriptive"] = descriptive()
    (config.path("artifacts") / "baseline_metrics.json").write_text(json.dumps(out, indent=1, default=str))
    return out
