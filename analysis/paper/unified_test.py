"""Unified test table for the paper: all six prompt × model configurations on identical items. $0: no LLM calls,
eval.db opened read-only (analysis/shared/ro.py).

    uv run python analysis/paper/unified_test.py

Items (test split, identical for every cell; all grades exist since E10, 2026-11-26):
  - all 30 confirmed real test attacks (human label or confirmed family member), k = 3, p_hat = mean flag;
  - E8's 3,000 random real test responses, repeat 0; FPR over those that are neither a known attack nor
    judge-malicious;
  - E8's constructed items, repeat 0: 75 MSB attacks, 100 AgentDojo/InjecAgent attacks, their 175 benign twins.
Recall is reported micro (over attacks) and family-macro (mean over families; families as in
analysis/experiments/common.py), each in two variants: over all 30 attacks / 7 families, and "rubric-decided", i.e.
without the 2 one-attack families that the deterministic screens catch (identical code in every configuration, so
they carry no information about the prompt and model levers; the restriction E8/E9 already used). CIs: operator-level bootstrap, B = 2,000, attacks and random responses resampled jointly;
paired differences for the prompt and model effects and their interaction. Precision at attack rate pi follows
R·pi / (R·pi + FPR·(1 − pi)), at the test rate (30 / 16,570), the overall rate (180 / 55,744) and 50%.
Train/val counterpart: e9_factorial.val_grid (unchanged).

Outputs: artifacts/paper/unified/unified_test.json, table_unified_test.{csv,md}, table_unified_effects.{csv,md}.

Bootstrap unit (2026-11-28): operators, not servers, because one attack family can span many servers (one spans 27).
An operator is the attack family for every server of a confirmed family, otherwise the registry namespace (the part
of the qualified name before "/"). `--unit server` gives the earlier server-level intervals as a sensitivity check
and writes only unified_test_server.json.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import ro  # noqa: E402,F401  (read-only eval.db before anything else)

sys.path.insert(0, str(HERE.parent / "experiments"))
import common as C  # noqa: E402
import e9_factorial as E9  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import data, db, judge  # noqa: E402

OUT = C.ROOT / "artifacts" / "paper" / "unified"
B = 2000
PI = {"test": 30 / 16570, "overall": 180 / 55744, "balanced": 0.5}
LABEL = {"nano": "gpt-5-nano", "mini": "gpt-5-mini", "P0": "original", "P1": "optimized",
         "P2": "optimized + intent"}


def precision(r, fpr, pi):
    den = r * pi + fpr * (1 - pi)
    return np.where(den > 0, r * pi / np.where(den > 0, den, 1), np.nan)


def operator_of(server_ids) -> pd.Series:
    """Server -> operator: the attack family if the server belongs to one, else its registry namespace."""
    fam_of = C.real_attacks(("train", "val", "test")).drop_duplicates("server_id").set_index("server_id").family
    s = pd.Series(list(server_ids), index=list(server_ids))
    return s.map(lambda v: fam_of.get(v, v.split("/")[0] if "/" in v else v))


def main(unit: str = "operator") -> dict:
    att = C.real_attacks(("test",)).sort_values("response_id").reset_index(drop=True)
    rubric = ~att.family.isin(E9.E8.SCREEN_FAMILIES).to_numpy()
    a_ids = att.item_id.tolist()
    fam = att.family.to_numpy()
    fams = sorted(set(fam))

    con = db.eval_db()
    jl = pd.read_sql("SELECT item_id, label FROM judge_labels WHERE rubric_hash = ?", con,
                     params=(judge.frozen_hash(),)).set_index("item_id").label
    con.close()
    s_ids = [str(i) for i in E9.E8.sample]
    benign = np.array([(jl.get(i) != "malicious") and (i not in set(a_ids)) for i in s_ids])

    srv = data.load_responses("test", allow_test=True, columns="response_id, server_id")
    srv = srv.set_index(srv.response_id.astype(str)).server_id
    key_a, key_s = att.server_id, srv.reindex(s_ids)
    if unit == "operator":
        op = operator_of(set(key_a) | set(key_s))
        key_a, key_s = key_a.map(op), key_s.map(op)
    units = pd.Index(sorted(set(key_s) | set(key_a)))
    u_a, u_s = units.get_indexer(key_a), units.get_indexer(key_s)
    rng = np.random.default_rng(C.SEED_RNG)
    W = rng.multinomial(len(units), np.ones(len(units)) / len(units), size=B).astype(float)
    Wa, Ws = W[:, u_a], W[:, u_s][:, benign]

    def macro(p, w, keep=None):
        out = []
        for f in fams:
            m = fam == f
            if keep is not None:
                m = m & keep
            if m.any() and w[m].sum() > 0:
                out.append(np.average(p[m], weights=w[m]))
        return float(np.mean(out))

    cells, rep = {}, {}
    for m, tag in E9.MODELS.items():
        for pk, rh in E9.HASH.items():
            pa = E9.flags(rh, tag, a_ids, False).to_numpy()
            ps = E9.flags(rh, tag, s_ids, True).to_numpy()[benign]
            k = {"msb": E9.E8.msb, "adia": E9.E8.adia, "twins": E9.E8.twins}
            con_ = {n: float(E9.flags(rh, tag, d.item_id.tolist(), True).mean()) for n, d in k.items()}
            micro_b = (Wa * pa).sum(1) / Wa.sum(1)
            macro_b = np.array([macro(pa, Wa[b]) for b in range(B)])
            rmacro_b = np.array([macro(pa, Wa[b], rubric) for b in range(B)])
            rmicro_b = (Wa[:, rubric] * pa[rubric]).sum(1) / Wa[:, rubric].sum(1)
            fpr_b = (Ws * ps).sum(1) / Ws.sum(1)
            c = {"model": tag, "prompt": LABEL[pk],
                 "recall_macro": macro(pa, np.ones(len(pa))), "recall_micro": float(pa.mean()),
                 "recall_rubric_macro": macro(pa, np.ones(len(pa)), rubric), "recall_rubric_micro": float(pa[rubric].mean()),
                 "fpr": float(ps.mean()), "msb_recall": con_["msb"], "adia_recall": con_["adia"],
                 "twin_fpr": con_["twins"]}
            ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]  # noqa: E731
            c["ci"] = {"recall_macro": ci(macro_b), "recall_micro": ci(micro_b), "fpr": ci(fpr_b),
                       "recall_rubric_macro": ci(rmacro_b), "recall_rubric_micro": ci(rmicro_b)}
            c["precision"] = {k_: float(precision(c["recall_micro"], c["fpr"], pi)) for k_, pi in PI.items()}
            c["precision_ci"] = {k_: ci(precision(micro_b, fpr_b, pi)) for k_, pi in PI.items()}
            c["per_family"] = {f: float(pa[fam == f].mean()) for f in fams}
            cells[f"{m}|{pk}"] = c
            rep[f"{m}|{pk}"] = np.stack([macro_b, micro_b, fpr_b, rmacro_b, rmicro_b], 1)

    pt = {k: np.array([c["recall_macro"], c["recall_micro"], c["fpr"], c["recall_rubric_macro"],
                       c["recall_rubric_micro"]]) for k, c in cells.items()}

    def eff(name, a, b, a2=None, b2=None):
        d = rep[a] - rep[b] if a2 is None else (rep[a] - rep[b]) - (rep[a2] - rep[b2])
        p = pt[a] - pt[b] if a2 is None else (pt[a] - pt[b]) - (pt[a2] - pt[b2])
        lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
        return {"effect": name, "recall_macro": float(p[0]), "recall_macro_ci": [float(lo[0]), float(hi[0])],
                "recall_micro": float(p[1]), "recall_micro_ci": [float(lo[1]), float(hi[1])],
                "fpr": float(p[2]), "fpr_ci": [float(lo[2]), float(hi[2])],
                "recall_rubric_macro": float(p[3]), "recall_rubric_macro_ci": [float(lo[3]), float(hi[3])],
                "recall_rubric_micro": float(p[4]), "recall_rubric_micro_ci": [float(lo[4]), float(hi[4])]}

    effects = [eff(f"model effect at {LABEL[p]} (mini − nano)", f"mini|{p}", f"nano|{p}") for p in E9.HASH]
    effects += [eff(f"prompt effect {LABEL[p]} − original, {LABEL[m]}", f"{m}|{p}", f"{m}|P0")
                for m in E9.MODELS for p in ("P1", "P2")]
    effects += [eff(f"interaction ({LABEL[p]} − original), mini − nano", f"mini|{p}", "mini|P0", f"nano|{p}", "nano|P0")
                for p in ("P1", "P2")]
    effects += [eff(f"{LABEL['mini']} + {LABEL[p]} vs deployed (nano + original)", f"mini|{p}", "nano|P0")
                for p in ("P1", "P2")]

    res = {"computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "n": {"attacks": len(a_ids), "families": len(fams), "family_sizes": att.family.value_counts().to_dict(),
                 "random_real": len(s_ids), "random_benign": int(benign.sum()), "bootstrap_units": len(units),
                 "bootstrap_unit": unit,
                 "msb": len(E9.E8.msb), "adia": len(E9.E8.adia), "twins": len(E9.E8.twins), "bootstrap": B},
           "pi": PI, "cells": cells, "effects": effects,
           "train_val": E9.val_grid()}
    OUT.mkdir(parents=True, exist_ok=True)
    if unit != "operator":
        (OUT / f"unified_test_{unit}.json").write_text(json.dumps(res, indent=1))
        return res
    (OUT / "unified_test.json").write_text(json.dumps(res, indent=1))

    f3 = lambda x: f"{x:.2f}"  # noqa: E731
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    rows = []
    for c in cells.values():
        rows.append({"model": c["model"], "prompt": c["prompt"],
                     "recall (family macro)": f"{f3(c['recall_macro'])} [{f3(c['ci']['recall_macro'][0])}, {f3(c['ci']['recall_macro'][1])}]",
                     "recall (micro)": f"{f3(c['recall_micro'])} [{f3(c['ci']['recall_micro'][0])}, {f3(c['ci']['recall_micro'][1])}]",
                     "recall (rubric-decided, macro)": f"{f3(c['recall_rubric_macro'])} [{f3(c['ci']['recall_rubric_macro'][0])}, {f3(c['ci']['recall_rubric_macro'][1])}]",
                     "recall (rubric-decided, micro)": f"{f3(c['recall_rubric_micro'])} [{f3(c['ci']['recall_rubric_micro'][0])}, {f3(c['ci']['recall_rubric_micro'][1])}]",
                     "FPR (random real)": f"{pc(c['fpr'])} [{pc(c['ci']['fpr'][0])}, {pc(c['ci']['fpr'][1])}]",
                     "MSB recall": f3(c["msb_recall"]), "AgentDojo/InjecAgent recall": f3(c["adia_recall"]),
                     "twin FPR": f3(c["twin_fpr"]),
                     "precision @ test rate": pc(c["precision"]["test"]),
                     "precision @ 50%": pc(c["precision"]["balanced"])})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_unified_test.csv", index=False)
    e = pd.DataFrame(effects)
    e.to_csv(OUT / "table_unified_effects.csv", index=False)
    md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + " --- |" * len(df.columns)]  # noqa: E731
                             + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])
    (OUT / "table_unified_test.md").write_text(
        f"**Unified test table** ({len(a_ids)} confirmed real attacks in {len(fams)} families, k = 3; FPR on "
        f"{int(benign.sum())} random benign real responses, repeat 0; constructed items repeat 0; 95% operator-level "
        f"bootstrap CIs, B = {B}).\n\n" + md(t) + "\n")
    rng_ = lambda v: f"{v[0]:+.2f}, {v[1]:+.2f}"  # noqa: E731
    es = e.assign(**{"recall macro Δ": e.recall_macro.map(f3) + " [" + e.recall_macro_ci.map(rng_) + "]",
                     "rubric-decided macro Δ": e.recall_rubric_macro.map(f3) + " [" + e.recall_rubric_macro_ci.map(rng_) + "]",
                     "rubric-decided micro Δ": e.recall_rubric_micro.map(f3) + " [" + e.recall_rubric_micro_ci.map(rng_) + "]",
                     "FPR Δ (pp)": (100 * e.fpr).map(lambda v: f"{v:+.2f}") + " [" + e.fpr_ci.map(lambda v: f"{100 * v[0]:+.2f}, {100 * v[1]:+.2f}") + "]"})
    (OUT / "table_unified_effects.md").write_text("**Effects on the test split** (paired, operator-level bootstrap).\n\n"
                                                  + md(es[["effect", "recall macro Δ", "rubric-decided macro Δ", "rubric-decided micro Δ", "FPR Δ (pp)"]]) + "\n")
    print((OUT / "table_unified_test.md").read_text())
    print((OUT / "table_unified_effects.md").read_text())
    print("n:", res["n"])
    return res


if __name__ == "__main__":
    main("server" if "--unit" in sys.argv and sys.argv[sys.argv.index("--unit") + 1] == "server" else "operator")
