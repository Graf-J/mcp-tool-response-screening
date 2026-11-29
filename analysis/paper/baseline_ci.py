"""Bootstrap intervals for the off-the-shelf baseline (ProtectAI DeBERTa-v3) on the paper's primary unit. $0.

    uv run python analysis/paper/baseline_ci.py

Reads the baseline's per-item scores and thresholds (artifacts/baseline_protectai/{scores.csv,results.json}),
checks that the point estimates in results.json are reproduced from scores.csv, checks that the server-level scheme
reproduces the intervals in results.json, and writes the operator-level intervals (same operators as
unified_test.py) to artifacts/paper/unified/baseline_protectai.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import unified_test as UT  # noqa: E402

BL = UT.C.ROOT / "artifacts" / "baseline_protectai"
B, SEED = 2000, 20261118


def intervals(df: pd.DataFrame, unit_of: pd.Series, t: float) -> dict:
    att = df[df.kind == "real_attack"]
    ben = df[(df.kind == "random_real") & (df.benign == True)]  # noqa: E712
    units = pd.Index(sorted(set(unit_of.reindex(df[df.kind.isin(["real_attack", "random_real"])].server_id))))
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(len(units), [1 / len(units)] * len(units), size=B).astype(float)
    wa, wb = W[:, units.get_indexer(unit_of.reindex(att.server_id))], W[:, units.get_indexer(unit_of.reindex(ben.server_id))]
    fa, fb = (att.score >= t).to_numpy(float), (ben.score >= t).to_numpy(float)
    rub = (att.rubric_decided == True).to_numpy()  # noqa: E712
    fam = att.family.to_numpy()
    micro = (wa * fa).sum(1) / wa.sum(1)
    fpr = (wb * fb).sum(1) / wb.sum(1)
    macro = []
    for b in range(B):
        vals = [np.average(fa[(fam == f) & rub], weights=wa[b][(fam == f) & rub])
                for f in sorted(set(fam[rub])) if wa[b][(fam == f) & rub].sum() > 0]
        macro.append(np.mean(vals) if vals else np.nan)
    ci = lambda x: [round(float(v), 6) for v in np.nanpercentile(x, [2.5, 97.5])]  # noqa: E731
    point_macro = np.mean([fa[(fam == f) & rub].mean() for f in sorted(set(fam[rub]))])
    return {"units": len(units), "recall_rubric_macro": round(float(point_macro), 6), "recall_rubric_macro_ci": ci(macro),
            "recall_micro_all30": round(float(fa.mean()), 6), "recall_micro_all30_ci": ci(micro),
            "fpr_random": round(float(fb.mean()), 6), "fpr_random_ci": ci(fpr)}


def main() -> dict:
    df = pd.read_csv(BL / "scores.csv", dtype={"item_id": str})
    res = json.loads((BL / "results.json").read_text())
    servers = sorted(set(df.server_id))
    by_server = pd.Series(servers, index=servers)
    by_operator = UT.operator_of(servers)
    out = {"source": str((BL / "results.json").relative_to(UT.C.ROOT)), "bootstrap_unit": "operator", "bootstrap_replicates": B, "operating_points": []}
    for o in res["operating_points"]:
        t = o["threshold"]
        s = intervals(df, by_server, t)
        for k in ("recall_rubric_macro", "recall_micro_all30", "fpr_random"):
            assert abs(s[k] - o[k]) < 1e-6, (o["name"], k, s[k], o[k])
        assert s["units"] == res["counts"]["bootstrap_units"]
        for k in ("recall_rubric_macro_ci", "recall_micro_all30_ci", "fpr_random_ci"):
            assert max(abs(a - b) for a, b in zip(s[k], o[k])) < 1e-6, (o["name"], k, s[k], o[k])
        op = intervals(df, by_operator, t)
        out["operating_points"].append({"name": o["name"], **op})
        print(o["name"], "server CIs reproduced; operator:", op)
    out["bootstrap_units"] = out["operating_points"][0]["units"]
    path = UT.OUT / "baseline_protectai.json"
    path.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
