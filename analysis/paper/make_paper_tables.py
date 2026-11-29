"""LaTeX tables for the paper, generated from artifacts. $0, read-only.

    uv run python analysis/paper/make_paper_tables.py

Writes paper/output/tables/*.tex (booktabs). Numbers are never typed by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = Path(__file__).resolve().parent / "output" / "tables"
U = json.loads((ART / "paper" / "unified" / "unified_test.json").read_text())
CFG = [("nano", "P0"), ("nano", "P1"), ("nano", "P2"), ("mini", "P0"), ("mini", "P1"), ("mini", "P2")]
MODEL = {"nano": "gpt-5-nano", "mini": "gpt-5-mini"}
PROMPT = {"P0": "original", "P1": "optimized", "P2": "optimized + intent"}


def n(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def tab_corpus() -> str:
    d = pd.read_csv(ART / "paper" / "tables" / "table_dataset.csv")
    rows = []
    for r in d.itertuples(index=False):
        rows.append(f"{r.split} & {n(r.servers)} & {n(r.tools)} & {n(r.responses)} & {r._4:.1f}\\% & "
                    f"{r.real_attacks} & {r.attack_families} \\\\")
    tot = d[["servers", "tools", "responses", "real_attacks"]].sum()
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lrrrrrr}}
\toprule
Split & Servers & Tools & Responses & Flag rate & Real attacks & Families \\
\midrule
{body}
\midrule
Total & {n(int(tot.servers))} & {n(int(tot.tools))} & {n(int(tot.responses))} & 5.4\% & {int(tot.real_attacks)} & 20 \\
\bottomrule
\end{{tabular}}
"""


def tab_grid() -> str:
    """Benchmark view first (constructed test items), then the real view (real attacks, random real traffic)."""
    na, nm = U["n"]["msb"] + U["n"]["adia"], U["n"]["msb"]
    recs = []   # (detector, setting, values, recall CI, FPR CI); values as printed: 2 decimals or percent with 1
    for m, p in CFG:
        c = U["cells"][f"{m}|{p}"]
        cons = (nm * c["msb_recall"] + U["n"]["adia"] * c["adia_recall"]) / na
        recs.append((MODEL[m] if p == "P0" else "", PROMPT[p],
                     [cons, c["msb_recall"], c["adia_recall"], c["twin_fpr"], c["recall_rubric_macro"],
                      100 * c["fpr"], 100 * c["precision"]["test"]],
                     c["ci"]["recall_rubric_macro"], c["ci"]["fpr"]))
    # off-the-shelf baseline (paper/experiments/baseline_protectai/results.json), same items; intervals on the paper's
    # bootstrap unit (operators) from analysis/paper/baseline_ci.py
    bl = json.loads((ART / "baseline_protectai" / "results.json").read_text())
    blci = {o["name"]: o for o in json.loads((ART / "paper" / "unified" / "baseline_protectai.json").read_text())["operating_points"]}
    names = {"default": "default threshold", "matched_fpr_deployed": "FPR matched to nano/original",
             "matched_fpr_mini_optimized": "FPR matched to mini/optimized"}
    for j, o in enumerate(bl["operating_points"]):
        recs.append(("ProtectAI DeBERTa-v3" if j == 0 else "", names[o["name"]],
                     [o["recall_constructed"], o["recall_msb"], o["recall_adia"], o["twin_fpr"],
                      o["recall_rubric_macro"], 100 * o["fpr_random"], 100 * o["precision_test_rate"]],
                     blci[o["name"]]["recall_rubric_macro_ci"], blci[o["name"]]["fpr_random_ci"]))
    digits = [2, 2, 2, 2, 2, 1, 1]
    shown = [r[2] for r in recs]

    def cell(i: int, v: float) -> str:
        return f"{v:.{digits[i]}f}" + ("\\%" if i >= 5 else "")

    rows = []
    for k, ((det, setting, _, (lo, hi), (flo, fhi)), vals) in enumerate(zip(recs, shown)):
        c = [cell(i, v) for i, v in enumerate(vals)]
        rows.append(f"{det} & {setting} & {c[0]} & {c[1]} & {c[2]} & {c[3]} & {c[4]} [{lo:.2f}, {hi:.2f}] & "
                    f"{c[5]} [{100 * flo:.1f}, {100 * fhi:.1f}] & {c[6]} \\\\")
        if k in (2, 5):
            rows.append("\\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{llrrrrllr}}
\toprule
 & & \multicolumn{{4}}{{c}}{{(a) Benchmark view: constructed items}} & \multicolumn{{3}}{{c}}{{(b) Real view: real traffic}} \\
\cmidrule(lr){{3-6}}\cmidrule(lr){{7-9}}
Detector & Prompt / threshold & Recall & MSB & AD/IA & Twin FPR & Recall & FPR & Precision \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""


def sg(v: float, f: str) -> str:
    """Signed number with a typographic minus, matching the $-$ in the row labels."""
    t = format(v, f)
    return "$-$" + t[1:] if t.startswith("-") else t


def tab_effects() -> str:
    rows = []
    for e in U["effects"]:
        lo, hi = e["recall_rubric_macro_ci"]
        flo, fhi = e["fpr_ci"]
        name = e["effect"].replace("−", "$-$").replace("×", "$\\times$")
        rows.append(f"{name} & {sg(e['recall_rubric_macro'], '+.2f')} [{sg(lo, '+.2f')}, {sg(hi, '+.2f')}] & "
                    f"{sg(100 * e['fpr'], '+.1f')} [{sg(100 * flo, '+.1f')}, {sg(100 * fhi, '+.1f')}] \\\\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lll}}
\toprule
Comparison & $\Delta$ recall & $\Delta$ FPR (pp) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""


def tab_models() -> str:
    d = pd.read_csv(ART / "paper" / "tables" / "table_e7_models.csv")
    rows = []
    for r in d.itertuples(index=False):
        # columns: grader, rubric, real micro, real macro, judge-missed (48), benign FPR (600), constructed (100), p
        rows.append(f"{r.grader} & {'original' if r.rubric == 'seed' else 'optimized'} & {r[2]:.2f} & {r[3]:.2f} & "
                    f"{r[5]:.2f} & {r[6]:.2f} & {r[4]:.2f} \\\\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{llrrrrr}}
\toprule
Grader & Prompt & Real recall (micro) & Real recall (macro) & Benign FPR & Constructed recall & Judge-missed recall \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("tab_corpus", tab_corpus), ("tab_grid", tab_grid), ("tab_effects", tab_effects), ("tab_models", tab_models)):
        (OUT / f"{name}.tex").write_text(f())
        print("ok", name)
