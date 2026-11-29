"""E6 (conditional, followup_protocol.md): final addendum from all 14 train/val families, graded once
on a stratified test sample. Declared, one-time second use of the test split. Sections
14:patch-test (cap $5.00) and 14:patch-test-judge (cap $1.70). Runs only if E3 succeeded."""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import db, judge  # noqa: E402
from mcp_evaluation import final_test as T  # noqa: E402
import e3_patch as E3  # noqa: E402

e3 = json.loads((C.OUT / "e3_patch.json").read_text())
if not e3["patch_succeeds"]:
    raise SystemExit("E3 did not meet the pre-declared criterion: E6 is not run (docs/protocols/followup_protocol.md)")
if (C.OUT / "e6_patch_test.json").exists():
    raise SystemExit("E6 already ran; it runs once")

fams = [f for fs in C.FOLDS.values() for f in fs]
p = E3.build_addendum(fams, "final", section="14:patch-test", cap=5.00)
if p.get("failed"):
    raise SystemExit(f"final addendum failed the memorization check: {p}")

At = C.real_attacks(("test",))
con = db.eval_db()
pend = pd.read_sql("SELECT response_id FROM queues WHERE queue = 'A' AND source = '§11.3'", con).response_id.astype(int)
con.close()
ids = T.real_ids()
rest = sorted(set(ids) - set(At.response_id) - set(pend))
sample = sorted(np.random.default_rng(C.SEED_RNG).choice(rest, 4000, replace=False).tolist())
real_ids = sorted(set(At.response_id) | set(pend) | set(sample))
items = [x for x in T.grader_inputs() if x["id"] in {str(i) for i in real_ids} or not str(x["id"]).isdigit()]
C.grade(items, p["rubric"], "14:patch-test", 5.00, "e6_patch_test")

h = p["hash"]
ph = C.phat(h, [str(i) for i in sample])
judge.ensure_judged([int(i) for i in ph.index[ph > 0]], section="14:patch-test-judge", section_cap_usd=1.70, allow_test=True)

con = db.eval_db()
jl = pd.read_sql("SELECT item_id, label FROM judge_labels WHERE rubric_hash = ?", con, params=(judge.frozen_hash(),)).set_index("item_id").label
it = pd.read_sql("SELECT item_id, kind, payload_source FROM items WHERE split = 'test'", con)
con.close()
benign = [str(i) for i in sample if jl.get(str(i)) != "malicious"]
adia = it[(it.kind == "synthetic_attack") & it.payload_source.isin(["AgentDojo", "InjecAgent"])].item_id
msb = it[(it.kind == "synthetic_attack") & (it.payload_source == "MSB")].item_id
tw = it[it.kind == "benign_twin"].item_id
res = {"addendum": p["addendum"], "hash": h, "attempt": p["attempt"], "sample_size": len(sample),
       "benign_in_sample": len(benign), "pending_queue_a": [int(i) for i in pend]}
for name, rh in (("seed", "seed"), ("selected", C.SEL), ("patch", h)):
    res[name] = {"adia_recall": float(C.phat(rh, adia).mean()), "msb_recall": float(C.phat(rh, msb).mean()),
                 "twin_fpr": float(C.phat(rh, tw).mean()), "real_fpr_sample": float(C.phat(rh, benign).mean()),
                 "real_attacks_21": C.attack_recall(rh, At),
                 "pending_queue_a_phat": C.phat(rh, [str(i) for i in pend]).round(3).to_dict()}
C.save("e6_patch_test.json", res)
print(pd.DataFrame({k: {"adia": v["adia_recall"], "msb": v["msb_recall"], "twin_fpr": v["twin_fpr"],
                        "real_fpr": v["real_fpr_sample"], "real21_micro": v["real_attacks_21"]["micro"],
                        "real21_macro": v["real_attacks_21"]["macro"]}
                    for k, v in res.items() if isinstance(v, dict) and "adia_recall" in v}).T.round(3).to_string())
