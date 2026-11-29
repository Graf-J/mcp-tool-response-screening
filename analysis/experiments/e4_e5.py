"""E4: the 12 non-selected finalists on the 21 known real test attacks (declared second use of the
test split, section 14:finalists-test, cap $0.30). E5: frozen judge on every real attack without a
judge label (section 14:judge, cap $0.50)."""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import common as C  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import judge  # noqa: E402
from mcp_evaluation import selection as S  # noqa: E402

At = C.real_attacks(("test",))
items = C.attack_items(At)
full = json.loads((C.ROOT / "artifacts" / "fullval_scores.json").read_text())
texts = S.candidates().drop_duplicates("hash").set_index("hash").rubric
others = [h for h in full if h not in ("seed", C.SEL)]
for h in others:
    C.grade(items, texts[h], "14:finalists-test", 0.30, "e4_finalists_test")
e4 = {full[h].get("run_index", h): C.attack_recall(h, At) for h in ["seed", C.SEL, *others]}
C.save("e4_finalists_test.json", e4)
print(pd.DataFrame({k: {"micro": v["micro"], "macro": v["macro"]} for k, v in e4.items()}).T.round(3).to_string())

every = C.real_attacks(("train", "val", "test"))
judged = judge.judged_ids(judge.frozen_hash())
todo = [int(i) for i in every.response_id if str(i) not in judged]
print("E5: real attacks without a judge label:", len(todo))
judge.ensure_judged(todo, section="14:judge", section_cap_usd=0.50, allow_test=True)
C.save("e5_judge.json", {"judged_now": len(todo)})
