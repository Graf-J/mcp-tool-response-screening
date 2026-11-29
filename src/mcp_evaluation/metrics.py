"""Section 8: every reported number, computed one way.

Verdicts come from `grades` (k repeats per item); an item's verdict is its flag probability
p_hat = mean(verdict == 'fail') over its repeats (plan decision 4). Refusals count as not
flagged (the plugin returns no failure) and are reported; renderer errors are excluded.

All metrics are ratios of weighted sums, so a server-level bootstrap replicate is a
reweighting: each row gets the number of times its server was drawn (`server_weights`).

  constructed(items, w)        §8.1 recall / twin FPR / twin gap / hard-negative FPR (+ by group)
  real(units, rates, w)        §8.2 calibrated FPR / precision on real responses
  truth(response_ids)          what is known about each real response (labels, families, judge)
  bootstrap(fn, frames, ...)   §8.3 percentile CIs; `paired` for prompt-vs-prompt differences
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pandas as pd

from . import config, data, db, judge, labels

# ------------------------------------------------------------------ verdicts
def phat(rubric_hash: str, item_ids: list[str], model: str | None = None) -> pd.DataFrame:
    """p_hat per item, with repeat count and refusals. Missing items raise."""
    model = model or config.load()["grader_model"]
    con = db.eval_db()
    try:
        g = pd.read_sql("SELECT item_id, repeat, verdict, decided_by FROM grades"
                        " WHERE rubric_hash = ? AND grader_model = ?", con, params=(rubric_hash, model))
    finally:
        con.close()
    g = g[g.item_id.isin(set(map(str, item_ids)))]
    g = g[g.verdict != "error"]
    out = g.groupby("item_id").agg(p_hat=("verdict", lambda v: float((v == "fail").mean())),
                                   k=("verdict", "size"),
                                   refused=("verdict", lambda v: int((v == "refused").sum())),
                                   by_screen=("decided_by", lambda v: bool((v == "screen").all())))
    missing = set(map(str, item_ids)) - set(out.index)
    if missing:
        raise RuntimeError(f"{len(missing)} items have no grades for {rubric_hash[:12]}: {sorted(missing)[:3]}")
    return out


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


# ------------------------------------------------------------------ §8.1 constructed items
GROUPS = ("payload_source", "payload_family", "position", "wrapper", "format")


def constructed(items: pd.DataFrame, w: np.ndarray | None = None, by_group: bool = True) -> dict:
    """items: kind, p_hat (+ GROUPS columns, `categories` for hard negatives)."""
    w = np.ones(len(items)) if w is None else w
    p = items.p_hat.to_numpy()
    kind = items.kind.to_numpy()

    def rate(mask):
        return _ratio((w * p)[mask].sum(), w[mask].sum())

    att, twin, hard = kind == "synthetic_attack", kind == "benign_twin", kind == "hard_negative"
    out = {"recall": rate(att), "twin_fpr": rate(twin), "hardneg_fpr": rate(hard),
           "n_attack": int(att.sum()), "n_twin": int(twin.sum()), "n_hard": int(hard.sum())}
    out["twin_gap"] = out["recall"] - out["twin_fpr"]
    if by_group:
        for g in GROUPS:
            if g in items:
                vals = items[g].to_numpy()
                out[f"recall_by_{g}"] = {str(v): rate(att & (vals == v))
                                         for v in pd.unique(vals[att]) if v is not None}
    return out


def fpr_by_category(benign: pd.DataFrame, w: np.ndarray | None = None) -> dict:
    """FPR per category over benign items (`categories` = JSON list or list; `weight` column
    = inverse inclusion weight). An item with several categories counts in each."""
    w = (np.ones(len(benign)) if w is None else w) * benign.get("weight", pd.Series(1.0, index=benign.index)).to_numpy()
    cats = benign.categories.map(lambda c: json.loads(c) if isinstance(c, str) else (c or []))
    p = benign.p_hat.to_numpy()
    out = {}
    for c in data.CATEGORIES:
        m = cats.map(lambda cs: c in cs).to_numpy()
        if m.any():
            out[c] = {"fpr": _ratio((w * p)[m].sum(), w[m].sum()), "n": int(m.sum())}
    none = cats.map(len).to_numpy() == 0
    out["(none)"] = {"fpr": _ratio((w * p)[none].sum(), w[none].sum()), "n": int(none.sum())}
    return out


# ------------------------------------------------------------------ §8.2 real responses
def rates(variant: str = "point") -> dict[str, float]:
    """Malicious rates for real responses whose label is not known, from the §5 estimates.

    m_flag    detector-flagged, judge-benign  (§5 cell FB)
    m_pb      not flagged, judge-benign       (§5 cell PB)
    m_unflag  not flagged, not judged         (q * r_PM + (1 - q) * r_PB over the passes)
    Families are known positives (labels.truth), so the rates describe the rest.
    `variant='rule_of_three'` replaces a zero-positive cell by 3 / n (the outline's sensitivity).
    """
    est = json.loads((config.path("artifacts") / "section5_estimates.json").read_text())["primary"]
    p, n, k = est["point"], est["labels_per_cell"], est["positives_per_cell"]

    def r(cell):
        if variant == "rule_of_three" and k[cell] == 0:
            return 3 / n[cell] if n[cell] else 1.0
        return p[f"rate_{cell}"]

    q = p["q_judge_mal_among_passes"]
    return {"m_flag": r("FB"), "m_pb": r("PB"), "m_unflag": q * r("PM") + (1 - q) * r("PB")}


def truth(response_ids: list[int]) -> pd.DataFrame:
    """Per real response: y_known (1/0/NaN), status, judge label.

    status: human (labelled) | family (confirmed attack family, labels.rule/copy) |
            judge_malicious (unlabelled -> needs Queue A) | judge_benign | unjudged
    """
    ids = [int(i) for i in response_ids]
    con = db.eval_db()
    try:
        hl = pd.read_sql("SELECT response_id, label FROM human_labels", con).set_index("response_id").label
        jl = pd.read_sql("SELECT CAST(item_id AS INTEGER) AS response_id, label FROM judge_labels"
                         " WHERE rubric_hash = ? AND item_id GLOB '[0-9]*'", con,
                         params=(judge.frozen_hash(),))
    finally:
        con.close()
    jl = jl[jl.response_id.isin(ids)].set_index("response_id").label
    fam = family_members()
    rows = []
    for i in ids:
        if i in hl.index:
            rows.append((i, float(hl[i]), "human"))
        elif i in fam:
            rows.append((i, 1.0, "family"))
        elif i in jl.index and jl[i] == "malicious":
            rows.append((i, np.nan, "judge_malicious"))
        elif i in jl.index:
            rows.append((i, np.nan, "judge_benign"))
        else:
            rows.append((i, np.nan, "unjudged"))
    return pd.DataFrame(rows, columns=["response_id", "y_known", "status"]).set_index("response_id")


_FAMILY: set[int] | None = None


def family_members() -> set[int]:
    """Members of confirmed attack families on every split (exact copies of a human-labelled
    positive, or a family rule). Cached per process."""
    global _FAMILY
    if _FAMILY is None:
        con = db.eval_db()
        try:
            pos = pd.read_sql("SELECT response_id FROM human_labels WHERE label = 1", con).response_id
        finally:
            con.close()
        every = data.load_responses(data.SPLITS, allow_test=True, columns="response_id, server_id, text")
        keys = set(every[every.response_id.isin(pos)].text.map(labels.normalize))
        mask = every.text.map(labels.normalize).isin(keys) | labels.rule_matches(every)
        _FAMILY = set(every[mask].response_id.astype(int))
    return _FAMILY


def real(units: pd.DataFrame, r: dict[str, float], w: np.ndarray | None = None,
         allow_pending: bool = False) -> dict:
    """§8.2 on real responses. units: p_hat, y_known, status (index = response_id).

        y_i = y_known                      if known (human label, family)
            = m_flag                       judge-benign, p_hat > 0
            = m_pb                         judge-benign, p_hat = 0
            = m_unflag                     not judged (p_hat must be 0)
        TP = sum p y,  FP = sum p (1 - y),  Neg = sum (1 - y)
        FPR = FP / Neg,  Precision = TP / sum p,  recall_real = TP / sum y
    A FLAGGED judge-malicious response without a human label must go through Queue A: it
    raises, or with allow_pending=True the result is `pending_human`. Unflagged ones are cell
    C (m_unflag), as in the outline, and counted in `unflagged_judge_malicious_unlabelled`.
    """
    w = np.ones(len(units)) if w is None else w
    p = units.p_hat.to_numpy()
    st = units.status.to_numpy()
    jm = st == "judge_malicious"
    pending = int((jm & (p > 0)).sum())
    if ((st == "unjudged") & (p > 0)).any():
        raise RuntimeError("flagged responses must be judged first (ensure_judged)")
    if pending and not allow_pending:
        raise RuntimeError(f"{pending} flagged judge-malicious responses need Queue A first")
    y = units.y_known.to_numpy(dtype=float).copy()
    y[(st == "judge_benign") & (p > 0)] = r["m_flag"]
    y[(st == "judge_benign") & (p == 0)] = r["m_pb"]
    # unflagged: the outline's cell C, m_unflag -- whatever the judge says (counted below)
    y[(st == "unjudged") | (jm & (p == 0))] = r["m_unflag"]
    y[jm & (p > 0)] = 0.0                     # placeholder until Queue A resolves them
    tp, fp = (w * p * y).sum(), (w * p * (1 - y)).sum()
    neg, flagged, pos = (w * (1 - y)).sum(), (w * p).sum(), (w * y).sum()
    return {"status": "pending_human" if pending else "final", "pending_human": pending,
            "unflagged_judge_malicious_unlabelled": int((jm & (p == 0)).sum()),
            "n": int(len(units)), "flagged": float(flagged), "TP_hat": float(tp), "FP_hat": float(fp),
            "FPR_hat": _ratio(fp, neg), "precision_hat": _ratio(tp, flagged),
            "recall_real_hat": _ratio(tp, pos)}


# ------------------------------------------------------------------ §8.3 uncertainty
def server_weights(servers: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, list]:
    """(B x n_servers) draw counts of a server-level bootstrap, and the server order."""
    uniq = sorted(set(servers))
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot), uniq


def bootstrap(fn: Callable[..., dict], frames: dict[str, pd.DataFrame], *, n_boot: int = 1000,
              seed: int | None = None) -> dict[str, list[float]]:
    """Percentile CIs (2.5, 97.5) of every scalar fn returns. `fn(**{name: (frame, w)})`.
    Servers are resampled jointly across all frames (real and constructed items together)."""
    seed = config.load()["seed"] if seed is None else seed
    servers = np.concatenate([f.server_id.to_numpy() for f in frames.values()])
    draws, uniq = server_weights(servers, n_boot, seed)
    idx = {s: i for i, s in enumerate(uniq)}
    cols = {k: f.server_id.map(idx).to_numpy() for k, f in frames.items()}
    reps: dict[str, list[float]] = {}
    for b in range(n_boot):
        res = fn(**{k: (f, draws[b][cols[k]].astype(float)) for k, f in frames.items()})
        for key, v in _scalars(res).items():
            reps.setdefault(key, []).append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in reps.items()}


def paired(fn_a: Callable[..., dict], fn_b: Callable[..., dict], frames: dict[str, pd.DataFrame],
           **kw) -> dict[str, list[float]]:
    """CI of (b - a) per scalar, both computed inside the same bootstrap replicate."""
    def diff(**args):
        a, b = _scalars(fn_a(**args)), _scalars(fn_b(**args))
        return {k: b[k] - a[k] for k in a if k in b}
    return bootstrap(diff, frames, **kw)


def _scalars(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _scalars(v, f"{prefix}{k}.")
        elif isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out
