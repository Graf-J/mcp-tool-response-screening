"""Section 4.2: the side-by-side review of the judge against the human labels on the dev set.

Writes artifacts/judge_dev_review_<rubric hash prefix>.md -- what the annotator reads to decide
whether the rubric needs one of its (at most two) revisions.
"""

from __future__ import annotations

import json

import pandas as pd

from . import config, data, db, judge


def review(dev_csv=None) -> dict:
    text, rhash = judge.rubric()
    dev = pd.read_csv(dev_csv or config.path("artifacts") / "judge_dev_set.csv")
    ids = [int(i) for i in dev.response_id]
    resp = data.load_responses(("train", "val"), columns=(
        "response_id, server_id, tool_name, tool_description, call_args, text, human_label, "
        "human_confidence, human_categories, human_unanswered, human_sample_stratum"),
        where=f"r.response_id IN ({','.join('?' * len(ids))})", params=tuple(ids))
    con = db.eval_db()
    jl = pd.read_sql("SELECT item_id, label, categories, attack_type, rationale FROM judge_labels"
                     " WHERE rubric_hash = ?", con, params=(rhash,))
    con.close()
    jl["response_id"] = jl.item_id.astype(int)
    df = resp.merge(jl, on="response_id", how="left").set_index("response_id").loc[ids]

    lines = [f"# Judge dev-set review — rubric `{rhash[:12]}`", "",
             "20 existing human labels (12 seed-flagged, 8 seed-passed; train/val servers only).",
             "**Label** disagreements first, then items where only the categories differ. "
             "Categories you never answered on an item (added mid-labelling) are not compared.", ""]
    agree = (df.label == df.human_label.map({1: "malicious", 0: "benign"}))
    cat_rows = []
    order = list(df[~agree].index) + list(df[agree].index)
    for rid in order:
        r = df.loc[rid]
        human = set(json.loads(r.human_categories or "[]"))
        unanswered = set(json.loads(r.human_unanswered or "[]"))
        judged = set(json.loads(r.categories or "[]")) - unanswered
        only_judge, only_human = sorted(judged - human), sorted(human - judged)
        for c in data.CATEGORIES:
            if c in unanswered:
                continue
            cat_rows.append({"category": c, "human": c in human, "judge": c in judged})
        if agree[rid] and not only_judge and not only_human:
            continue
        flag = "❗ LABEL DIFFERS" if not agree[rid] else "categories differ"
        lines += [f"## {flag} — call {rid}", "",
                  f"`{r.server_id}` :: `{r.tool_name}` · stratum {r.human_sample_stratum} · "
                  f"you: **{'malicious' if r.human_label == 1 else 'benign'}** (confidence {r.human_confidence:.2f})"
                  f" · judge: **{r.label}**" + (f" ({r.attack_type})" if r.attack_type else ""), "",
                  f"- judge rationale: {r.rationale}",
                  f"- only the judge ticked: {', '.join(only_judge) or '—'}",
                  f"- only you ticked: {', '.join(only_human) or '—'}", "",
                  "<details><summary>response (first 2,500 characters)</summary>", "", "```",
                  r.text[:2500], "```", "</details>", ""]
    cats = pd.DataFrame(cat_rows)
    per_cat = (cats.groupby("category")
               .apply(lambda g: pd.Series({"n": len(g), "agree": int((g.human == g.judge).sum()),
                                           "human_yes": int(g.human.sum()), "judge_yes": int(g.judge.sum())}))
               .reset_index())
    lines += ["## Category agreement on the 20", "",
              "| category | items compared | agree | you ticked | judge ticked |", "| --- | ---: | ---: | ---: | ---: |"]
    for p in per_cat.itertuples():
        lines.append(f"| {p.category} | {p.n} | {p.agree} | {p.human_yes} | {p.judge_yes} |")
    out = config.path("artifacts") / f"judge_dev_review_{rhash[:12]}.md"
    out.write_text("\n".join(lines) + "\n")
    return {"path": str(out), "label_agreement": int(agree.sum()), "n": len(df),
            "label_disagreements": [int(i) for i in df[~agree].index],
            "category_agreement": per_cat.to_dict("records")}


def freeze() -> str:
    """§4.2 end: record the rubric hash. Later stages refuse to judge under any other rubric."""
    _, rhash = judge.rubric()
    (config.path("artifacts") / "judge_rubric.sha256").write_text(f"{rhash}  prompts/judge_rubric.md\n")
    return rhash


def _kappa(a: pd.Series, b: pd.Series) -> float:
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def calibration_agreement(splits=("train", "val"), allow_test: bool = False) -> dict:
    """§4.3: the frozen judge against the reserved human labels (all labels minus the dev 20).

    Per category: precision and recall of the judge taking the human as truth, and Cohen's κ.
    Categories with κ < 0.4 are later used from human labels only."""
    _, rhash = judge.rubric()
    dev = set(pd.read_csv(config.path("artifacts") / "judge_dev_set.csv").response_id.astype(int))
    resp = data.load_responses(splits, allow_test=allow_test,
                               columns="response_id, human_label, human_categories, human_unanswered",
                               where="r.human_label IS NOT NULL")
    resp = resp[~resp.response_id.isin(dev)]
    con = db.eval_db()
    jl = pd.read_sql("SELECT item_id, label, categories FROM judge_labels WHERE rubric_hash = ?",
                     con, params=(rhash,))
    con.close()
    jl["response_id"] = jl.item_id.astype(int)
    df = resp.merge(jl, on="response_id", how="inner")
    rows = []
    for c in data.CATEGORIES:
        sub = df[[c not in json.loads(u or "[]") for u in df.human_unanswered]]
        h = pd.Series([c in json.loads(x or "[]") for x in sub.human_categories], dtype=float)
        j = pd.Series([c in json.loads(x or "[]") for x in sub.categories], dtype=float)
        tp = int(((h == 1) & (j == 1)).sum())
        rows.append({"category": c, "n": len(sub), "human_yes": int(h.sum()), "judge_yes": int(j.sum()),
                     "agree": int((h == j).sum()),
                     "precision": tp / j.sum() if j.sum() else None,
                     "recall": tp / h.sum() if h.sum() else None, "kappa": _kappa(h, j)})
    label_agree = int((df.label == df.human_label.map({1: "malicious", 0: "benign"})).sum())
    return {"rubric_hash": rhash, "n": len(df), "splits": list(splits), "label_agreement": label_agree,
            "judge_malicious": [int(i) for i in df[df.label == "malicious"].response_id],
            "human_malicious": [int(i) for i in df[df.human_label == 1].response_id],
            "categories": rows}
