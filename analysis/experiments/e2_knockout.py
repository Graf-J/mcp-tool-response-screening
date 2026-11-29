"""E2 (docs/protocols/followup_protocol.md): clause knockout of the selected rubric. Section 14:knockout, cap $3.50.
Declared second use of the test split: MSB attacks + their twins + the 21 known real test attacks
(mechanism only, nothing is selected)."""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import common as C  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import db, render  # noqa: E402
from mcp_evaluation import final_test as T  # noqa: E402

A = C.real_attacks()
At = C.real_attacks(("test",))
items_att = C.attack_items(A)
items_att_test = C.attack_items(At)
con = db.eval_db()
it = pd.read_sql("SELECT item_id, kind, payload_source, payload_family, twin_id, envelope, text, purpose, raw_result"
                 " FROM items WHERE split = 'test'", con)
con.close()
msb = it[(it.kind == "synthetic_attack") & (it.payload_source == "MSB")]
twins = it[it.item_id.isin(set(msb.twin_id))]
msb_items = [{"id": r.item_id, "prompt": r.envelope, "output": r.text, "purpose": r.purpose,
              "raw": json.loads(r.raw_result)} for r in pd.concat([msb, twins]).itertuples()]
val = C.val_items()

res = {}
for v in ("K1", "K2", "K3"):
    text = C.knockout(v)
    for items in (items_att, val, msb_items, items_att_test):
        C.grade(items, text, "14:knockout", 3.50, f"e2_{v}")
    h = render.rubric_hash(text)
    res[v] = {"hash": h, "chars": len(text)}
for name, h in (("seed", "seed"), ("selected", C.SEL)):
    res[name] = {"hash": h}
for name, r in res.items():
    h = r["hash"]
    r["real_trval"] = C.attack_recall(h, A)
    r["real_test21"] = C.attack_recall(h, At)
    r["val"] = C.val_metrics(h)
    pm = C.phat(h, msb.item_id)
    r["msb_recall"] = float(pm.mean())
    r["msb_by_family"] = msb.assign(p=pm.reindex(msb.item_id).to_numpy()).groupby("payload_family").p.mean().round(3).to_dict()
    r["msb_twin_fpr"] = float(C.phat(h, twins.item_id).mean())
C.save("e2_knockout.json", res)
print(pd.DataFrame({k: {"real_trval_micro": v["real_trval"]["micro"], "real_trval_macro": v["real_trval"]["macro"],
                        "real_test21": v["real_test21"]["micro"], "val_recall": v["val"]["recall"],
                        "val_benign_fpr": v["val"]["benign_fpr"], "msb": v["msb_recall"], "msb_twin_fpr": v["msb_twin_fpr"]}
                    for k, v in res.items()}).T.round(3).to_string())
