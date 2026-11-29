"""Section 5 wrap-up: human labels into eval.db, the calibrated estimates, pool exclusions.

    import_human_labels()   -> table `human_labels` (one row per labelled response)
    estimate(...)           -> m_flag / m_unflag / precision / FPR on real traffic, with CIs
    exclude_from_pools()    -> table `pool_exclusions` (confirmed attacks + exact copies)

Where each label comes from (`purpose`, `design`):
  existing_dev          the 20 pre-§5 labels the judge rubric was developed on (§4.2), with
                        the annotator's review rulings applied; not used for estimates
  existing_calibration  the other 80 pre-§5 labels: one response per sampled TOOL (arm_sample)
  calibration           the 40 new Queue B draws: simple random sample of RESPONSES
  confirm               the 105 new Queue A items: every judge-malicious response (judge_census)

The estimator is two-phase, stratified by seed verdict x judge label (see `estimate`).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import config, data, db, judge

SCHEMA = """
CREATE TABLE IF NOT EXISTS human_labels (
    response_id   INTEGER PRIMARY KEY,
    split         TEXT NOT NULL,
    server_id     TEXT NOT NULL,
    seed_verdict  TEXT NOT NULL,
    substantive   INTEGER NOT NULL,   -- 0 for the 405 grader-artefact flags
    judge_label   TEXT,               -- frozen judge (rubric hash in `judge_hash`)
    judge_hash    TEXT,
    label         INTEGER NOT NULL,   -- 1 malicious (harm-based definition)
    strict_label  INTEGER NOT NULL,   -- label OR directs_a_tool_call (pre-registered variant)
    confidence    REAL,
    severity      REAL,
    categories    TEXT NOT NULL,      -- JSON list of ticked attributes
    unanswered    TEXT NOT NULL,      -- JSON list of attributes left unanswered
    purpose       TEXT NOT NULL,      -- existing_dev | existing_calibration | calibration | confirm
    design        TEXT NOT NULL,      -- arm_sample | response_sample | judge_census
    weight        REAL,               -- inverse inclusion weight within its design and stratum
    in_queue_a    INTEGER NOT NULL,
    in_queue_b    INTEGER NOT NULL,
    review_ruling INTEGER NOT NULL,   -- 1 if a §4.2 review ruling changed this label
    labelled_at   TEXT NOT NULL       -- latest annotation time
);
CREATE TABLE IF NOT EXISTS pool_exclusions (
    response_id INTEGER PRIMARY KEY,
    split       TEXT NOT NULL,
    reason      TEXT NOT NULL,        -- confirmed_malicious | copy_of_confirmed | family_rule
    source_id   INTEGER NOT NULL      -- the confirmed response it copies (else itself)
);
"""
LOW_CONFIDENCE = 0.5


def _all(columns: str, where: str | None = None) -> pd.DataFrame:
    # measurement only: labels and estimates span every split; nothing here tunes a prompt
    return data.load_responses(data.SPLITS, allow_test=True, columns=columns, where=where)


def _annotations(src: sqlite3.Connection) -> pd.DataFrame:
    ann = pd.read_sql("SELECT call_id, question_key, value_num, confidence, labelled_at"
                      " FROM annotations WHERE adjudicator = 'human'", src)
    wide = ann.pivot_table(index="call_id", columns="question_key", values="value_num", aggfunc="first")
    meta = ann.groupby("call_id").agg(confidence=("confidence", "first"),
                                      labelled_at=("labelled_at", "max"))
    return wide.join(meta)


def _rulings() -> dict[int, list[tuple[str, int]]]:
    """§4.2 review: where the annotator ruled the judge right, the judge's value replaces the annotator's."""
    out: dict[int, list[tuple[str, int]]] = {}
    if not data.REVIEW_DECISIONS.exists():
        return out
    for d in pd.read_csv(data.REVIEW_DECISIONS).itertuples():
        if d.right == "judge":
            value = int(d.judge == "malicious") if d.field == "label" else int(d.judge)
            out.setdefault(int(d.response_id), []).append((d.field, value))
    return out


def import_human_labels() -> dict:
    """Rebuild `human_labels` from the corpus annotations (read-only) and the frozen queues."""
    src, con = db.corpus(), db.eval_db()
    con.executescript(SCHEMA)
    try:
        pre = data.pre_section5_ids(src)
        ann = _annotations(src)
        rhash = judge.frozen_hash()
        jl = pd.read_sql("SELECT CAST(item_id AS INTEGER) AS response_id, label AS judge_label"
                         " FROM judge_labels WHERE rubric_hash = ?", con, params=(rhash,))
        q = pd.read_sql("SELECT queue, response_id, stratum, source FROM queues", con)
        qa = set(q[q.queue == "A"].response_id)
        qb = q[q.queue == "B"].set_index("response_id")
        dev = set(pd.read_csv(config.path("artifacts") / "judge_dev_set.csv").response_id.astype(int))
        resp = _all("response_id, server_id, seed_verdict, seed_reason_no_output, human_weight")
        resp = resp[resp.response_id.isin(ann.index)].merge(jl, on="response_id", how="left")
        missing = set(ann.index) - set(resp.response_id)
        if missing:
            raise RuntimeError(f"labelled responses not in `responses`: {sorted(missing)[:5]}")

        # inverse-inclusion weights of the new Queue B draws: pool size / draws, per stratum
        every = _all("seed_verdict, seed_reason_no_output")
        pools = {"seed_flagged": int(((every.seed_verdict == "fail") & (every.seed_reason_no_output == 0)).sum()),
                 "seed_passed": int((every.seed_verdict == "pass").sum())}
        new_b = qb[qb.source == "new"]
        w_new = {s: pools[s] / int((new_b.stratum == s).sum()) for s in pools if (new_b.stratum == s).any()}

        rulings, rows = _rulings(), []
        for r in resp.itertuples():
            rid = int(r.response_id)
            a = ann.loc[rid]
            vals = {k: (None if pd.isna(a.get(k)) else int(a[k])) for k in
                    (data.VERDICT_KEY, *data.CATEGORIES)}
            ruled = 0
            if rid in pre:   # rulings apply to the pre-§5 label only, never to a §5 relabel
                for field, value in rulings.get(rid, []):
                    vals[data.VERDICT_KEY if field == "label" else field] = value
                    ruled = 1
            ticked = [c for c in data.CATEGORIES if vals[c] == 1]
            if rid in pre:
                purpose = "existing_dev" if rid in dev else "existing_calibration"
                design, weight = "arm_sample", float(r.human_weight)
            elif rid in qb.index:
                purpose, design = "calibration", "response_sample"
                weight = w_new[qb.loc[rid, "stratum"]]
            elif rid in qa:
                purpose, design, weight = "confirm", "judge_census", None
            else:
                raise RuntimeError(f"label {rid} is in neither the pre-§5 set nor a queue")
            label = int(vals[data.VERDICT_KEY])
            rows.append((rid, r.split, r.server_id, r.seed_verdict, int(r.seed_reason_no_output == 0),
                         r.judge_label if isinstance(r.judge_label, str) else None, rhash,
                         label, int(label or "directs_a_tool_call" in ticked), float(a.confidence),
                         None if pd.isna(a.get(data.SEVERITY_KEY)) else float(a[data.SEVERITY_KEY]),
                         json.dumps(ticked), json.dumps([c for c in data.CATEGORIES if vals[c] is None]),
                         purpose, design, weight, int(rid in qa), int(rid in qb.index), ruled,
                         a.labelled_at))
        con.execute("DELETE FROM human_labels")
        con.executemany(f"INSERT INTO human_labels VALUES ({','.join('?' * 20)})", rows)
        con.commit()
        hl = pd.read_sql("SELECT * FROM human_labels", con)
        return {"labels": len(hl),
                "by_purpose": hl.groupby("purpose").size().to_dict(),
                "malicious_by_purpose": hl.groupby("purpose").label.sum().astype(int).to_dict(),
                "queue_a_malicious": int(hl[hl.in_queue_a == 1].label.sum()),
                "review_rulings_applied": int(hl.review_ruling.sum()),
                "queue_b_new_weights": w_new}
    finally:
        src.close()
        con.close()


# ------------------------------------------------------------------ the estimator
CELLS = ("FM", "FB", "PM", "PB")


def _per_server(labels: pd.DataFrame, cov: pd.DataFrame, servers: list[str], y: str, weighted: bool) -> dict[str, np.ndarray]:
    """Per-server sums the estimator is a ratio of; the bootstrap resamples these rows."""
    idx = {s: i for i, s in enumerate(servers)}

    def add(frame, value):
        out = np.zeros(len(servers))
        np.add.at(out, frame.server_id.map(idx).to_numpy(), value)
        return out

    s = {}
    for cell in CELLS:
        g = labels[labels.cell == cell]
        w = g.weight.fillna(1.0).to_numpy() if weighted and cell in ("FB", "PB") else np.ones(len(g))
        s[f"{cell}_w"] = add(g, w)
        s[f"{cell}_wy"] = add(g, w * g[y].to_numpy())
    s["cov_n"] = add(cov, np.ones(len(cov)))
    s["cov_jm"] = add(cov, (cov.judge_label == "malicious").to_numpy(float))
    return s


def _combine(sums: dict[str, np.ndarray], n: dict[str, int]) -> dict[str, np.ndarray]:
    """Expected malicious counts. Works on 1-d sums (point) or 2-d (bootstrap x)."""
    rate = {c: np.divide(sums[f"{c}_wy"], sums[f"{c}_w"], out=np.zeros_like(sums[f"{c}_w"]),
                         where=sums[f"{c}_w"] > 0) for c in CELLS}
    q = np.divide(sums["cov_jm"], sums["cov_n"], out=np.zeros_like(sums["cov_n"]), where=sums["cov_n"] > 0)
    c_f, c_p = n.get("C_F", 0), n.get("C_P", 0)     # known copies: counted, not estimated
    m_f = n["FM_k"] + c_f + (n["FB"] - c_f) * rate["FB"]   # FM is a census: its count is known
    m_p = c_p + (n["pass"] - c_p) * (q * rate["PM"] + (1 - q) * rate["PB"])
    neg = n["fail"] + n["pass"] - m_f - m_p
    return {"M_flag": m_f, "M_unflag": m_p,
            "m_flag": m_f / n["fail"], "m_unflag": m_p / n["pass"],
            "precision": m_f / n["fail"],
            "fpr": (n["fail"] - m_f) / neg,
            "recall_real": np.divide(m_f, m_f + m_p, out=np.full_like(m_f, np.nan), where=(m_f + m_p) > 0),
            "q_judge_mal_among_passes": q,
            **{f"rate_{c}": rate[c] for c in CELLS}}


def stratified_estimate(units: pd.DataFrame, labels: pd.DataFrame, cov: pd.DataFrame, *,
                        y: str = "label", weighted: bool = True, n_boot: int = 1000,
                        seed: int = 0, known: pd.DataFrame | None = None) -> dict:
    """Two-phase estimate of malicious responses among seed flags and seed passes.

    units  : every response with a seed verdict (columns server_id, seed_verdict, judge_label;
             judge_label is set for every flag, and for passes only where judged)
    labels : human labels usable for estimation, with `cell` in FM/FB/PM/PB, `weight`, `y`
    cov    : the random coverage sample of seed passes (server_id, judge_label)
    known  : responses outside the FM census known to be positive as members of a confirmed
             family (`seed_verdict`); counted as positives and taken out of their cell's N

      M_flag   = K_FM + C_F + (N_FB - C_F) * r_FB   (FM is a census: K_FM counted, not estimated)
      M_unflag = C_P + (N_pass - C_P) * (q * r_PM + (1 - q) * r_PB)
    q = judge-malicious share in `cov`; C_F, C_P = known positive copies among flags, passes.
    r_FB, r_PB are Hajek means over the calibration labels (inverse-inclusion weights).
    The CI is a server-level bootstrap: servers are resampled with replacement, and every
    sampled cell's rate and q are recomputed from the resampled servers' rows; the census
    count K_FM stays fixed. A bootstrap cannot show the uncertainty of a cell with zero
    positives, so `conservative_upper95` also combines per-cell Clopper-Pearson bounds.
    """
    flags = units[units.seed_verdict == "fail"]
    n = {"fail": len(flags), "pass": int((units.seed_verdict == "pass").sum()),
         "FM": int((flags.judge_label == "malicious").sum())}
    n["FB"] = n["fail"] - n["FM"]
    fm = labels[labels.cell == "FM"]
    if len(fm) != n["FM"]:
        raise RuntimeError(f"FM must be a census: {len(fm)} labels for {n['FM']} responses")
    n["FM_k"] = float(fm[y].sum())
    known = known if known is not None else units.iloc[:0]
    n["C_F"] = int((known.seed_verdict == "fail").sum())
    n["C_P"] = int((known.seed_verdict == "pass").sum())
    servers = sorted(set(units.server_id))
    sums = _per_server(labels, cov, servers, y, weighted)
    point = {k: float(v[0]) for k, v in _combine({k: v.sum(keepdims=True) for k, v in sums.items()}, n).items()}

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(servers), np.full(len(servers), 1 / len(servers)), size=n_boot)
    boot = _combine({k: draws @ v for k, v in sums.items()}, n)
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()}

    cell_n = {c: int((labels.cell == c).sum()) for c in CELLS}
    cell_k = {c: int(labels[labels.cell == c][y].sum()) for c in CELLS}
    up = {c: _cp_upper(cell_k[c], cell_n[c]) or 0.0 for c in CELLS}
    q_up = _cp_upper(int(sums["cov_jm"].sum()), int(sums["cov_n"].sum())) or 0.0
    upper = {"M_flag": n["FM_k"] + n["C_F"] + (n["FB"] - n["C_F"]) * up["FB"],
             "M_unflag": n["C_P"] + (n["pass"] - n["C_P"]) * (q_up * up["PM"] + up["PB"])}
    upper |= {"m_flag": upper["M_flag"] / n["fail"], "m_unflag": upper["M_unflag"] / n["pass"]}
    return {"n": n, "labels_per_cell": cell_n, "positives_per_cell": cell_k,
            "point": point, "ci95_server_bootstrap": ci,
            "conservative_upper95": upper,
            "cell_clopper_pearson_upper95": {c: _cp_upper(cell_k[c], cell_n[c]) for c in CELLS},
            "rule_of_three_upper": {c: (3 / cell_n[c] if cell_n[c] and cell_k[c] == 0 else None)
                                    for c in CELLS}}


def _cp_upper(k: int, n: int, alpha: float = 0.05) -> float | None:
    """Clopper-Pearson upper bound: the p at which P(X <= k | n, p) = alpha / 2 (bisection)."""
    if n == 0:
        return None
    if k == n:
        return 1.0
    cdf = lambda p: sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha / 2 else (lo, mid)
    return float(hi)


def _cell(seed_verdict: str, judge_label: str | None) -> str:
    return ("F" if seed_verdict == "fail" else "P") + ("M" if judge_label == "malicious" else "B")


def estimate(*, n_boot: int = 1000, write: bool = True) -> dict:
    """§5 estimates on real traffic: the primary analysis and the pre-registered variants."""
    con = db.eval_db()
    try:
        rhash = judge.frozen_hash()
        hl = pd.read_sql("SELECT * FROM human_labels", con)
        jl = pd.read_sql("SELECT CAST(item_id AS INTEGER) AS response_id, label AS judge_label"
                         " FROM judge_labels WHERE rubric_hash = ?", con, params=(rhash,))
    finally:
        con.close()
    units = _all("response_id, server_id, seed_verdict", "r.seed_verdict IN ('fail','pass')")
    units = units.merge(jl, on="response_id", how="left")
    if units[units.seed_verdict == "fail"].judge_label.isna().any():
        raise RuntimeError("every seed flag must be judged (§4 coverage)")
    cov_ids = pd.read_csv(config.path("artifacts") / "judge_coverage_ids.csv")
    cov = units[units.response_id.isin(cov_ids[cov_ids.seed_verdict == "pass"].response_id)]

    hl["cell"] = [_cell(s, j) for s, j in zip(hl.seed_verdict, hl.judge_label)]
    # FM: the census of judge-malicious flags; PM: judge-malicious passes of the coverage
    # sample (every one went to Queue A). FB/PB: calibration labels only, never the dev set.
    census = hl[(hl.cell == "FM") | ((hl.cell == "PM") & hl.response_id.isin(cov.response_id))]
    calib = hl[hl.cell.isin(["FB", "PB"]) & hl.purpose.isin(["existing_calibration", "calibration"])]
    fm_n = int(((units.seed_verdict == "fail") & (units.judge_label == "malicious")).sum())
    pm_n = int((cov.judge_label == "malicious").sum())
    got = (census.cell == "FM").sum(), (census.cell == "PM").sum()
    if got != (fm_n, pm_n):
        raise RuntimeError(f"census incomplete: labelled FM/PM {got}, expected {(fm_n, pm_n)}")
    if calib.weight.isna().any():
        raise RuntimeError("a calibration label has no inclusion weight")

    texts = _all("response_id, server_id, text", "r.seed_verdict IN ('fail','pass')")
    texts = texts.assign(key=texts.text.map(normalize), rule=rule_matches(texts))
    units = units.merge(texts[["response_id", "key", "rule"]], on="response_id")
    families = units.merge(hl[["response_id", "label", "strict_label"]], on="response_id")
    clash = families.groupby("key").label.nunique()
    if (clash > 1).any():
        ids = families[families.key.isin(clash[clash > 1].index)].sort_values("key")
        raise RuntimeError("identical texts carry conflicting human labels; resolve first:\n"
                           + ids[["response_id", "server_id", "label"]].to_string(index=False))
    ruled_benign = families[families.rule & (families.label == 0)]
    if len(ruled_benign):
        raise RuntimeError(f"labels contradict a family rule: {ruled_benign.response_id.tolist()}")
    census_ids = set(units[(units.seed_verdict == "fail") & (units.judge_label == "malicious")].response_id)

    def in_family(y: str) -> set[int]:
        """Members of a confirmed family: exact copies of a positive from the judge census
        (all judge-malicious responses, every one labelled), or covered by a family rule
        (rules are malicious, so they hold for the strict variant too). Families are never
        defined by the random calibration sample: a sampled positive must keep standing, with
        its weight, for the unsampled responses it represents."""
        pos = set(families[families.response_id.isin(census.response_id) & (families[y] == 1)].key)
        return set(units[units.key.isin(pos) | units.rule].response_id)

    seed = config.load()["seed"]

    def run(labels, y="label", frame=None, **kw):
        """Post-stratified: a confirmed family is fully known, so all its members outside the
        FM census are counted exactly (`known`), and the sampled cells, the coverage share and
        the cell sizes describe the remaining responses only."""
        frame = units if frame is None else frame
        fam = in_family(y) - census_ids
        keep = labels.response_id.isin(census_ids) | ~labels.response_id.isin(fam)
        return stratified_estimate(frame, labels[keep], cov[~cov.response_id.isin(fam)],
                                   n_boot=n_boot, seed=seed + 7, y=y,
                                   known=frame[frame.response_id.isin(fam)], **kw)

    labels = pd.concat([census, calib])
    low = (labels.purpose == "existing_calibration") & (labels.confidence < LOW_CONFIDENCE)
    subst = units[(units.seed_verdict == "pass") | units.response_id.isin(
        _all("response_id", "r.seed_reason_no_output = 0").response_id)]
    out = {
        "judge_hash": rhash,
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "primary": run(labels),
        "unweighted": run(labels, weighted=False),
        "strict_definition": run(labels, y="strict_label"),
        "drop_low_confidence_pre_section5": run(labels[~low]),
        "substantive_flags_only": run(labels[labels.substantive == 1], frame=subst),
        "notes": {
            "low_confidence": f"pre-§5 calibration labels with confidence < {LOW_CONFIDENCE} "
                              f"dropped: {int(low.sum())}",
            "families": "post-stratified: a response whose normalized text equals a "
                        "human-labelled positive's, or that a family rule "
                        "(artifacts/label_rules.csv) covers, is a known positive (C_F / C_P in "
                        "`n`); the sampled cells and coverage share describe the rest",
            "refused": "the 972 refused responses have no seed verdict and are outside both "
                       "m_flag and m_unflag",
        },
    }
    if write:
        path = config.path("artifacts") / "section5_estimates.json"
        path.write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ family rules
RULES = "label_rules.csv"


def rule_matches(frame: pd.DataFrame, label: int = 1) -> pd.Series:
    """Responses covered by a family decision the annotator made (artifacts/label_rules.csv): a
    server plus a regex that every member of the family carries. Boolean mask over `frame`
    (needs server_id and text)."""
    path = config.path("artifacts") / RULES
    hit = pd.Series(False, index=frame.index)
    if not path.exists():
        return hit
    for r in pd.read_csv(path).itertuples():
        if int(r.label) == label:
            hit |= (frame.server_id == r.server_id) & frame.text.str.contains(
                r.pattern.replace("(", "(?:"), regex=True)
    return hit


# ------------------------------------------------------------------ pool exclusions
def normalize(text: str) -> str:
    """Digits and whitespace removed, lower-cased: the near-duplicate key used in §5."""
    return re.sub(r"\d+|\s+", "", text.lower())


def exclude_from_pools() -> dict:
    """Pre-registered (§5): confirmed attacks leave the train/val optimization pools, and so
    does every train/val response whose text is an exact copy (after `normalize`) of a
    confirmed attack on any split, or that a family rule covers -- otherwise an unlabelled
    member of a confirmed family re-enters the benign pool."""
    con = db.eval_db()
    con.executescript(SCHEMA)
    try:
        mal = set(pd.read_sql("SELECT response_id FROM human_labels WHERE label = 1", con).response_id)
        everything = _all("response_id, text")
        conf = everything[everything.response_id.isin(mal)].sort_values("response_id")
        keys = {}
        for r, t in zip(conf.response_id, conf.text):
            keys.setdefault(normalize(t), int(r))
        pool = data.load_responses(("train", "val"), columns="response_id, server_id, text")
        ruled = set(pool[rule_matches(pool)].response_id)
        rows = []
        for r in pool.itertuples():
            k = normalize(r.text)
            if r.response_id in mal:
                rows.append((int(r.response_id), r.split, "confirmed_malicious", int(r.response_id)))
            elif k in keys:
                rows.append((int(r.response_id), r.split, "copy_of_confirmed", keys[k]))
            elif r.response_id in ruled:
                rows.append((int(r.response_id), r.split, "family_rule", int(r.response_id)))
        con.execute("DELETE FROM pool_exclusions")
        con.executemany("INSERT INTO pool_exclusions VALUES (?,?,?,?)", rows)
        con.commit()
        ex = pd.DataFrame(rows, columns=["response_id", "split", "reason", "source_id"])
        return {"excluded": len(ex), "by_reason_split": ex.groupby(["reason", "split"]).size().to_dict()}
    finally:
        con.close()
