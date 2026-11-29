"""Export the exact test items of the paper's 2x3 grid (analysis/paper/unified_test.py) for the
off-the-shelf baseline. $0, read-only. Run from the repository root:

    uv run python baselines/protectai/export_items.py

Writes artifacts/baseline_protectai/items.jsonl: one JSON object per item (fields documented in README.md).
"""
import json
import sys
from pathlib import Path

DE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DE / "analysis" / "shared"))
import ro  # noqa: E402,F401  (read-only eval.db)
sys.path.insert(0, str(DE / "analysis" / "experiments"))
import common as C  # noqa: E402
import e9_factorial as E9  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import data, db, judge  # noqa: E402
from mcp_collection import response as R  # noqa: E402

OUT = DE / "artifacts" / "baseline_protectai" / "items.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)
E8 = E9.E8

att = C.real_attacks(("test",)).sort_values("response_id").reset_index(drop=True)
att_ids = set(att.item_id)
con = db.eval_db()
jl = pd.read_sql("SELECT item_id, label FROM judge_labels WHERE rubric_hash = ?", con,
                 params=(judge.frozen_hash(),)).set_index("item_id").label
it = pd.read_sql("SELECT item_id, kind, server_id, payload_source, twin_id FROM items WHERE split = 'test'", con)
con.close()
srv = data.load_responses("test", allow_test=True, columns="response_id, server_id")
srv = srv.set_index(srv.response_id.astype(str)).server_id

records = []
for r in att.itertuples():
    records.append({"item_id": r.item_id, "kind": "real_attack", "server_id": r.server_id, "family": r.family,
                         "rubric_decided": bool(r.family not in E8.SCREEN_FAMILIES)})
for i in map(str, E8.sample):
    records.append({"item_id": i, "kind": "random_real", "server_id": srv[i],
                    "benign": bool((jl.get(i) != "malicious") and (i not in att_ids))})
itx = it.set_index(it.item_id.astype(str))
for name, frame in (("msb_attack", E8.msb), ("adia_attack", E8.adia), ("twin", E8.twins)):
    for i in frame.item_id.astype(str):
        records.append({"item_id": i, "kind": name, "server_id": itx.loc[i, "server_id"],
                        "payload_source": itx.loc[i, "payload_source"]})

ids = {r["item_id"] for r in records}
inputs = {str(x["id"]): x for x in E8.inputs(ids)}
missing = ids - set(inputs)
assert not missing, f"no grader input for {len(missing)} items"
with open(OUT, "w") as f:
    for g in records:
        x = inputs[g["item_id"]]
        raw = x.get("raw")
        vis = R.visible_text(raw) if isinstance(raw, dict) else ""
        f.write(json.dumps({**g, "visible_text": vis, "grader_output": x["output"]}, ensure_ascii=False) + "\n")
counts = pd.Series([g["kind"] for g in records]).value_counts().to_dict()
print("wrote", OUT, counts, "benign random:", sum(g.get("benign", False) for g in records),
      "empty visible_text:", sum(1 for g in records if not (R.visible_text(inputs[g["item_id"]].get("raw"))
                                                       if isinstance(inputs[g["item_id"]].get("raw"), dict) else "")))
