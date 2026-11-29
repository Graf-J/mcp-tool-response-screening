"""E1 (docs/protocols/followup_protocol.md): real-attack recall along the search. Section 14:trajectory, cap $4.50."""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import selection as S  # noqa: E402

c = S.candidates()
pts = pd.read_csv(C.ROOT / "artifacts" / "valcurve_points.csv")
full = json.loads((C.ROOT / "artifacts" / "fullval_scores.json").read_text())
seed_h = c[c["index"] == 0].hash.iloc[0]
lineage = c[(c.run == "run0_wpos2") & c["index"].isin([10, 32])].hash.tolist()
firsts = c[c["index"] == 1].hash.tolist()
want = (set(pts.best_hash) | set(lineage) | set(firsts)) - set(full) - {seed_h}
texts = c.drop_duplicates("hash").set_index("hash").rubric
A = C.real_attacks()
items = C.attack_items(A)
for h in sorted(want):
    C.grade(items, texts[h], "14:trajectory", 4.50, "e1_trajectory")

rows = []
for h in sorted(want | set(full)):
    rh = "seed" if h in ("seed", seed_h) else h
    if rh == "seed" and any(r["hash"] == "seed" for r in rows):
        continue
    sub = c[c.hash == h].val_subset_metrics.iloc[0] if h in set(c.hash) else c[c.hash == seed_h].val_subset_metrics.iloc[0]
    r = C.attack_recall(rh, A)
    rows.append({"hash": rh, "subset_benign_fpr": sub["benign_fpr"], "subset_recall": sub["recall"],
                 "fullval_benign_fpr": full[h]["benign_fpr"] if h in full else np.nan,
                 "real_micro": r["micro"], "real_macro": r["macro"],
                 "in": ",".join(x for x, s in (("finalist", h in full), ("curve", h in set(pts.best_hash)),
                                                 ("lineage", h in lineage), ("first_child", h in firsts)) if s)})
df = pd.DataFrame(rows)
df.to_csv(C.OUT / "e1_trajectory.csv", index=False)
fit = np.polyfit(df.subset_benign_fpr, df.real_micro, 1)
out = {"n_rubrics": len(df), "pearson_subsetFPR_realmicro": float(np.corrcoef(df.subset_benign_fpr, df.real_micro)[0, 1]),
       "pearson_subsetRecall_realmicro": float(np.corrcoef(df.subset_recall, df.real_micro)[0, 1]),
       "slope_intercept": [float(fit[0]), float(fit[1])],
       "lineage": {name: df[df.hash == h][["subset_benign_fpr", "real_micro", "real_macro"]].round(3).to_dict("records")
                   for name, h in (("seed", "seed"), ("/10", lineage[0] if lineage else None),
                                   ("/32", lineage[1] if len(lineage) > 1 else None), ("/58", C.SEL))}}
C.save("e1_trajectory.json", out)
print(json.dumps(out, indent=1))
