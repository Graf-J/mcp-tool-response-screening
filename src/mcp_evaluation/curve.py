"""§12 optimization curve, on validation data only (decision of 2026-11-13).

    points(branch, excluded)   per run, the best-so-far candidate at each discovery under the
                               §11.2 rule applied to the logged subset metrics (panel A)
    heldout(hashes)            the distinct points scored at k = 3 on the validation items GEPA
                               never scored: the full validation pool minus its 300-item subset
                               (panel B)

`branch` is the branch that applied in §11.2 (primary or fallback); while no candidate of a
run qualifies yet, the point is the seed.
"""

from __future__ import annotations

import pickle

import pandas as pd

from . import baseline, config, grader, optimize, selection

SECTION = "12:valcurve"


def discovery_calls(run: str) -> list[int]:
    with open(config.path("artifacts") / "gepa_runs" / run / "gepa_state.bin", "rb") as f:
        return list(pickle.load(f)["num_metric_calls_by_discovery"])


def points(branch: str, excluded: set[str]) -> pd.DataFrame:
    floor = selection.RECALL_FLOOR if branch == "primary" else selection.SEED_REF["recall"]
    c = selection.candidates()
    for k in ("recall", "twin_gap", "benign_fpr"):
        c[k] = c.val_subset_metrics.map(lambda d, k=k: d[k])
    c["length"] = c.rubric.str.len()
    rows = []
    for run, g in c.groupby("run"):
        calls = discovery_calls(run)
        g = g.sort_values("index")
        seed = g.iloc[0]
        for i in range(len(g)):
            seen = g.iloc[: i + 1]
            ok = seen[~seen.hash.isin(excluded) & (seen.recall >= floor)
                      & (seen.twin_gap >= selection.SEED_REF["twin_gap"])]
            best = (ok.assign(f3=ok.benign_fpr.round(3)).sort_values(["f3", "length"]).iloc[0]
                    if len(ok) else seed)
            rows.append({"run": run, "index": int(g.iloc[i]["index"]), "metric_calls": calls[i],
                         "best_index": int(best["index"]), "best_hash": best.hash,
                         "is_seed": best.hash == seed.hash, "recall": best.recall,
                         "twin_gap": best.twin_gap, "benign_fpr": best.benign_fpr})
    return pd.DataFrame(rows)


def heldout_ids() -> set[str]:
    sub = {e.item_id for e in optimize.val_subset(optimize.examples("val"))}
    return set(baseline.pool("val").item_id) - sub


def heldout(texts: dict[str, str | None], cap_usd: float = 20.0) -> dict[str, dict]:
    """k = 3 on the full validation pool (the subset part is cached), metrics on the held-out part."""
    p = baseline.pool("val")
    keep = heldout_ids()
    items = baseline.grader_items(p)            # subset part is served from the cache
    out = {}
    for h, text in texts.items():
        grader.grade_items(items, rubric_text=text, repeats=3, section=SECTION,
                           section_cap_usd=cap_usd, purpose="valcurve")
        f = baseline.pool_frame("val", h)
        out[h] = baseline.evaluate_pool(f[f.item_id.isin(keep)])
    return out
