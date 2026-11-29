"""Regenerate every paper figure and table from stored grades and artifacts. $0: no LLM calls,
eval.db opened read-only (analysis/shared/ro.py).

    uv run --group paper python analysis/paper/make_paper_outputs.py

Outputs: artifacts/paper/figures/*.png|pdf, artifacts/paper/tables/*.md|csv, artifacts/paper/README.md.
After the annotator labels Queue A, import the labels and refresh the test reports first; that refreshes the
test reports this script reads.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import ro  # noqa: E402,F401  (patches db.eval_db to a read-only connection before anything else)

sys.path.insert(0, str(HERE.parent / "experiments"))
import common as C  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mcp_evaluation import baseline, metrics  # noqa: E402

ART = C.ROOT / "artifacts"
OUT = ART / "paper"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ style (validated palette; markers carry the rubric)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLOR = {"gpt-5-nano": "#2a78d6", "gpt-5-mini": "#eb6834", "gpt-5.4-nano": "#1baf7a", "gpt-5-nano@medium": "#6250d6"}
MODEL_NAME = {"gpt-5-nano": "gpt-5-nano", "gpt-5-mini": "gpt-5-mini", "gpt-5.4-nano": "gpt-5.4-nano",
              "gpt-5-nano@medium": "gpt-5-nano (medium effort)"}
RUBRIC_MARK = {"seed": "o", "selected": "s", "addendum": "D"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "font.family": "DejaVu Sans"})


def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def save_table(df: pd.DataFrame, name: str, caption: str) -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(f"{caption}\n\n" + markdown(df) + "\n")


def markdown(df: pd.DataFrame) -> str:
    cell = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v)  # noqa: E731
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    return "\n".join([head, rule] + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def jload(p: Path) -> dict:
    return json.loads(p.read_text())


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------ shared data: train/val real attacks, validation benign items
A = C.real_attacks()
pool = baseline.pool("val")
BENIGN = pool[pool.kind.isin(["real_fp", "real_pass", "benign_twin", "hard_negative"])].item_id.tolist()


def point(rh: str, tag: str) -> tuple[float, float] | None:
    """(benign FPR on the 600 validation benign items, real-attack recall on the 150 train/val attacks)."""
    try:
        fpr = metrics.phat(rh, BENIGN, model=tag).p_hat.mean()
        rec = metrics.phat(rh, A.item_id.tolist(), model=tag).p_hat.mean()
    except RuntimeError:
        return None
    return float(fpr), float(rec)


# ================================================================== Figure 1: the trade-off line and who leaves it
e1 = pd.read_csv(ART / "followup" / "e1_trajectory.csv")
nano = []
for h in e1.hash:
    p = point(h, "gpt-5-nano")
    if p:
        nano.append((h, *p))
nano = pd.DataFrame(nano, columns=["hash", "fpr", "recall"])
fit = np.polyfit(nano.fpr, nano.recall, 1)
r_nano = float(np.corrcoef(nano.fpr, nano.recall)[0, 1])
others = []
for tag in ("gpt-5.4-nano", "gpt-5-nano@medium", "gpt-5-mini"):
    for rname, rh in (("seed", "seed"), ("selected", C.SEL)):
        p = point(rh, tag)
        if p:
            others.append({"model": tag, "rubric": rname, "fpr": p[0], "recall": p[1]})
others = pd.DataFrame(others)
b1 = jload(ART / "followup" / "e7_models.json").get("stage_b1", {}).get("folds", {})

OFFSET = {"gpt-5-nano (medium effort) / selected": (4, 9), "gpt-5.4-nano / selected": (7, -13),
          "gpt-5-nano / selected": (7, -11), "gpt-5-nano / seed": (7, -12), "F1": (7, 3), "F2": (7, -12), "F3": (7, 3)}
fig, ax = plt.subplots(figsize=(7.4, 5.0))
xs = np.linspace(0, 0.55, 50)
ax.plot(xs, np.clip(fit[0] * xs + fit[1], 0, 1), color=MODEL_COLOR["gpt-5-nano"], lw=1.2, ls="--", zorder=1)
ax.scatter(nano.fpr, nano.recall, s=26, color=MODEL_COLOR["gpt-5-nano"], alpha=0.55, edgecolor=SURF, lw=0.8, zorder=2,
           label=f"gpt-5-nano, {len(nano)} rubrics from the search (r = {r_nano:.2f})")
for _, r in nano[nano.hash.isin(["seed", C.SEL])].iterrows():
    nm = "seed" if r.hash == "seed" else "selected"
    ax.scatter(r.fpr, r.recall, s=80, marker=RUBRIC_MARK[nm], color=MODEL_COLOR["gpt-5-nano"], edgecolor=SURF, lw=1.5, zorder=4)
    ax.annotate(f"gpt-5-nano / {nm}", (r.fpr, r.recall), xytext=OFFSET.get(f"gpt-5-nano / {nm}", (7, -3)),
                textcoords="offset points", fontsize=8, color=INK)
for _, r in others.iterrows():
    ax.scatter(r.fpr, r.recall, s=80, marker=RUBRIC_MARK[r.rubric], color=MODEL_COLOR[r.model], edgecolor=SURF, lw=1.5, zorder=4)
    lab = f"{MODEL_NAME[r.model]} / {r.rubric}"
    ax.annotate(lab, (r.fpr, r.recall), xytext=OFFSET.get(lab, (7, -3)), textcoords="offset points", fontsize=8, color=INK)
for fold, v in b1.items():
    ax.scatter(v["benign_fpr"], v["heldout_micro"], s=70, marker=RUBRIC_MARK["addendum"], color=MODEL_COLOR["gpt-5-mini"],
               edgecolor=SURF, lw=1.5, zorder=4)
    ax.annotate(f"gpt-5-mini / selected + intent addendum (unseen {fold})", (v["benign_fpr"], v["heldout_micro"]),
                xytext=OFFSET[fold], textcoords="offset points", fontsize=7.5, color=INK2)
ax.set_xlim(0, 0.55)
ax.set_ylim(0, 1.03)
ax.set_xlabel("False positive rate on 600 benign validation items")
ax.set_ylabel("Recall on 150 confirmed real attacks (train/val)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.16), frameon=False, fontsize=8)
ax.set_title("Real-attack recall follows the false positive rate for gpt-5-nano; gpt-5-mini leaves the line",
             loc="left", fontsize=10.5)
save_fig(fig, "fig1_tradeoff_by_model")
pd.DataFrame([{"model": "gpt-5-nano", "rubric": h if h == "seed" else ("selected" if h == C.SEL else h[:12]),
               "fpr": f, "recall": rc} for h, f, rc in nano.itertuples(index=False)] + others.to_dict("records")
             ).to_csv(TAB / "fig1_points.csv", index=False)

# ================================================================== Figure 2: test split, E8 (declared second use)
e8 = jload(ART / "followup" / "e8_test_mini.json")
N_BENIGN = 2999
labels8 = {"nano/seed": ("gpt-5-nano", "seed", "gpt-5-nano / seed (deployed)"),
           "nano/selected": ("gpt-5-nano", "selected", "gpt-5-nano / selected"),
           "mini/R1": ("gpt-5-mini", "selected", "gpt-5-mini / selected"),
           "mini/R2": ("gpt-5-mini", "addendum", "gpt-5-mini / selected + intent addendum")}
fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.axvspan(0, 0.02, ymin=0.30 / 1.03, ymax=1, color="#0ca30c", alpha=0.07, lw=0)
ax.text(0.0005, 1.0, "pre-declared success region\n(recall ≥ 0.30, FPR ≤ 2%)", fontsize=7.5, color=INK2, va="top")
rows8 = []
for k, (model, rub, lab) in labels8.items():
    v = e8[k]
    fp = round(v["fpr_random_real"] * N_BENIGN)
    lo, hi = wilson(fp, N_BENIGN)
    y = v["real_rubric_families_macro"]
    ax.errorbar(v["fpr_random_real"], y, xerr=[[v["fpr_random_real"] - lo], [hi - v["fpr_random_real"]]], fmt="none",
                ecolor=MODEL_COLOR[model], elinewidth=1.5, capsize=3, zorder=2)
    ax.scatter(v["fpr_random_real"], y, s=90, marker=RUBRIC_MARK[rub], color=MODEL_COLOR[model], edgecolor=SURF, lw=1.5, zorder=3)
    ax.annotate(lab, (v["fpr_random_real"], y), xytext=(8, 4), textcoords="offset points", fontsize=8, color=INK)
    rows8.append({"configuration": lab, "real attacks, rubric-decided families (macro)": round(y, 3),
                  "real attacks, all 21 (micro)": round(v["real_all_micro"], 3),
                  "after Queue A, 27 attacks: rubric families (macro) / micro":
                      f"{v['updated_rubric_families_macro']:.3f} / {v['updated_all_micro']:.3f}" if "updated_all_micro" in v else "",
                  "FPR random real traffic": f"{100 * v['fpr_random_real']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]",
                  "MSB recall": round(v["msb_recall"], 3), "AgentDojo/InjecAgent recall": round(v["adia_recall"], 3),
                  "twin FPR": round(v["twin_fpr"], 3)})
ax.set_xlim(0, 0.065)
ax.set_ylim(0, 1.03)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("False positive rate on 3,000 random real test responses (Wilson 95%)")
ax.set_ylabel("Recall on real test attacks\n(4 rubric-decided families, macro)")
ax.set_title("Test split (servers never used before): gpt-5-mini beats the deployed configuration", loc="left", fontsize=10.5)
save_fig(fig, "fig2_test_split_models")
save_table(pd.DataFrame(rows8), "table_e8_test_models",
           "**Table: test split, declared second use (E8).** gpt-5-mini k = 3 on real attacks, k = 1 elsewhere; "
           "gpt-5-nano from the §11.3 grades. Constructed recall of gpt-5-mini is likely inflated (it rewrote those items).")

# ================================================================== Figure 3: pre-registered test result (paired CIs)
tr = jload(ART / "test_results.json")
P, CI = tr["point"], tr["point"]["ci95_paired_selected_minus_seed"]
rows = [("Recall, constructed attacks", "constructed.recall", +1), ("Recall, MSB (unseen benchmark)", "constructed.msb_recall", +1),
        ("Recall, confirmed real attacks", "real.recall_confirmed_real", +1), ("Twin false positive rate", "constructed.twin_fpr", -1),
        ("Real-traffic false positive rate", "real.FPR_hat", -1), ("Real-traffic precision", "real.precision_hat", +1),
        ("Twin gap", "constructed.twin_gap", +1)]


def pv(who: str, key: str) -> float:
    a, b = key.split(".", 1)
    return P[who][a][b]


fig, ax = plt.subplots(figsize=(8.6, 3.8))
for i, (lab, key, sgn) in enumerate(rows[::-1]):
    lo, hi = sorted([sgn * CI[key][0] * 100, sgn * CI[key][1] * 100])
    d = sgn * (pv("selected", key) - pv("seed", key)) * 100
    col = "#0ca30c" if lo > 0 else ("#d03b3b" if hi < 0 else INK2)
    ax.plot([lo, hi], [i, i], color=col, lw=2.5, solid_capstyle="round")
    ax.plot(d, i, "o", color=col, ms=8, mec=SURF, mew=2)
    ax.text(max(hi, d) + 1.5, i, f"{d:+.1f} pp", va="center", fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows[::-1]])
ax.set_xlim(-65, 35)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Selected − seed in pp, right = better (paired 95% CI, server bootstrap)")
ax.set_title(f"Pre-registered test (gpt-5-nano, k = 3){' — real precision pending Queue A' if tr['status'] != 'final' else ''}",
             loc="left", fontsize=10.5)
save_fig(fig, "fig3_preregistered_test")
t2 = []
for lab, key, _ in rows:
    t2.append({"metric": lab, "seed": round(pv("seed", key), 4), "selected": round(pv("selected", key), 4),
               "paired 95% CI (selected − seed)": f"[{CI[key][0]:+.3f}, {CI[key][1]:+.3f}]"})
save_table(pd.DataFrame(t2), "table_preregistered_test",
           f"**Table: pre-registered test (§11.3), gpt-5-nano, k = 3.** Status: {tr['status']}"
           + (f" ({tr['confirmed_real_attacks']} confirmed real test attacks)." if tr["status"] == "final"
              else " (real precision/recall are `pending_human` until Queue A is labelled)."))

# ================================================================== Figure 4: clause knockout (E2)
e2 = jload(ART / "followup" / "e2_knockout.json")
order = [("seed", "seed"), ("selected", "selected"), ("K1", "K1: service exemptions removed"),
         ("K2", "K2: requested-content clause removed"), ("K3", "K3: both removed")]
panels = [("Real attacks, train/val (150)", lambda v: v["real_trval"]["micro"]),
          ("MSB recall, test (75)", lambda v: v["msb_recall"]),
          ("Benign FPR, validation (600)", lambda v: v["val"]["benign_fpr"])]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, (title, f) in zip(axes, panels):
    vals = [f(e2[k]) for k, _ in order]
    ys = np.arange(len(order))[::-1]
    ax.hlines(ys, 0, vals, color=GRID, lw=2)
    ax.scatter(vals, ys, s=60, color=MODEL_COLOR["gpt-5-nano"], edgecolor=SURF, lw=1.5, zorder=3)
    for x, y in zip(vals, ys):
        ax.text(x + 0.02, y, f"{x:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.05)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(np.arange(len(order))[::-1])
axes[0].set_yticklabels([lab for _, lab in order])
fig.suptitle("Clause knockout (gpt-5-nano): removing the exemptions restores MSB, not real attacks",
             x=0.01, ha="left", fontsize=10.5)
save_fig(fig, "fig4_clause_knockout")
save_table(pd.DataFrame([{"rubric": lab, "real attacks train/val (micro)": round(e2[k]["real_trval"]["micro"], 3),
                          "real attacks train/val (macro)": round(e2[k]["real_trval"]["macro"], 3),
                          "real test 21 (micro)": round(e2[k]["real_test21"]["micro"], 3),
                          "val recall": round(e2[k]["val"]["recall"], 3), "val benign FPR": round(e2[k]["val"]["benign_fpr"], 3),
                          "MSB recall (test)": round(e2[k]["msb_recall"], 3), "MSB twin FPR (test)": round(e2[k]["msb_twin_fpr"], 3)}
                         for k, lab in order]),
           "table_e2_knockout", "**Table: clause knockout (E2), gpt-5-nano, k = 3.** MSB and the 21 test attacks are a declared second use of the test split.")

# ================================================================== tables without figures
bal = pd.DataFrame(jload(ART / "section2_splits.json")["balance"])
att_split = C.real_attacks(("train", "val", "test"))
if "split" not in att_split.columns:
    from mcp_evaluation import data  # noqa: E402
    sp = data.load_responses(data.SPLITS, allow_test=True, columns="response_id, server_id")
    att_split = att_split.merge(sp[["response_id", "split"]], on="response_id", how="left")
counts = att_split.groupby("split").agg(real_attacks=("response_id", "size"), attack_families=("family", "nunique"))
t1 = bal[["split", "servers", "tools", "responses", "flag_rate"]].merge(counts, left_on="split", right_index=True, how="left")
t1 = t1.rename(columns={"flag_rate": "plugin flag rate (%)"})
save_table(t1, "table_dataset", "**Table: dataset and server-disjoint splits.** Real attacks = human-confirmed or confirmed family member.")

sel = jload(ART / "selection.json")
mem = sel["memorization"]
save_table(pd.DataFrame([{"unique candidates": mem["unique_candidates"], "excluded (memorization)": mem["excluded"],
                          "with a train 8-gram": mem["with_train_8gram"], "generic-name-only (sensitivity)": mem["generic_name_only_sensitivity"],
                          "branch": sel["branch"], "selected": sel["selected_run_index"],
                          "val recall": round(sel["full_val_selected"]["recall"], 3),
                          "val twin gap": round(sel["full_val_selected"]["twin_gap"], 3),
                          "val benign FPR": round(sel["full_val_selected"]["benign_fpr"], 3)}]),
           "table_selection", "**Table: candidates and pre-registered selection.** Counts in `selection.json` cover the run "
           "set at selection time; over all six runs 239 of 389 unique candidates were excluded (2026-11-13).")

e7 = jload(ART / "followup" / "e7_models.json")
t7 = []
for k, v in e7.items():
    if isinstance(v, dict) and "real_micro" in v:
        tag, rub = k.split("|")
        t7.append({"grader": MODEL_NAME.get(tag, tag), "rubric": rub, "real micro": round(v["real_micro"], 3),
                   "real macro": round(v["real_macro"], 3), "judge-missed attacks (48)": round(v["real_judge_benign"], 3),
                   "benign FPR (600)": round(v["benign_fpr"], 3), "constructed recall (100)": round(v["constructed_recall"], 2),
                   "sign-flip p vs gpt-5-nano": v.get("sign_flip_p_vs_nano")})
save_table(pd.DataFrame(t7), "table_e7_models", "**Table: grader model comparison on train/val (E7), k = 1.**")

lin = jload(ART / "followup" / "e1_trajectory.json")["lineage"]
save_table(pd.DataFrame([{"candidate": k, **v[0]} for k, v in lin.items() if v]).round(3), "table_e1_lineage",
           "**Table: lineage of the selected prompt (E1), gpt-5-nano.** Subset benign FPR from the GEPA runs; recall on 150 train/val real attacks.")

# ================================================================== Figure 5: prompt × model grid (E9)
e9p = ART / "followup" / "e9_factorial.json"
if e9p.exists():
    e9 = jload(e9p)
    PNAME = {"P0": "original", "P1": "optimized", "P2": "optimized + intent criteria"}
    PMARK = {"P0": "o", "P1": "s", "P2": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (key, xk, yk, xmax, region, title) in zip(axes, [
            ("trainval", "fpr", "recall_macro", 0.55, (0.10, 0.30), "Train/val: 150 real attacks, 600 benign items"),
            ("test", "fpr", "recall_primary", 0.16, (0.02, 0.30), "Test split: real attacks vs 3,000 random real responses")]):
        cells = e9[key] if key == "trainval" else e9["test"]["cells"]
        ax.add_patch(matplotlib.patches.Rectangle((0, region[1]), region[0], 1.03 - region[1], color="#0ca30c", alpha=0.08, lw=0))
        ax.text(region[0], 1.0, " usable", fontsize=8, color=INK2, va="top")
        for m, tag in (("nano", "gpt-5-nano"), ("mini", "gpt-5-mini")):
            xs = [cells[f"{m}|{pk}"][xk] for pk in ("P0", "P1", "P2")]
            ys = [cells[f"{m}|{pk}"][yk] for pk in ("P0", "P1", "P2")]
            for i in range(2):
                ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                            arrowprops=dict(arrowstyle="->", color=MODEL_COLOR[tag], lw=1.2, alpha=0.7))
            for pk, x, y in zip(("P0", "P1", "P2"), xs, ys):
                ax.scatter(x, y, s=85, marker=PMARK[pk], color=MODEL_COLOR[tag], edgecolor=SURF, lw=1.5, zorder=3)
                off = {"trainval|nano|P1": (12, -3), "trainval|nano|P2": (12, 11), "trainval|mini|P2": (6, 24),
                       "trainval|nano|P0": (7, -11)}.get(f"{key}|{m}|{pk}", (7, 4))
                ax.annotate(f"{tag} / {PNAME[pk]}", (x, y), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                            ha="right" if off[0] < 0 else "left")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1.03)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("False positive rate")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_ylabel("Real-attack recall (family macro)")
    fig.suptitle("Neither prompt optimization nor a larger model alone reaches a usable point; the combination does",
                 x=0.01, ha="left", fontsize=10.5)
    save_fig(fig, "fig5_prompt_by_model")
    rows9 = []
    for k, c in e9["test"]["cells"].items():
        m, pk = k.split("|")
        v = e9["trainval"][k]
        rows9.append({"grader": "gpt-5-nano" if m == "nano" else "gpt-5-mini", "prompt": PNAME[pk],
                      "train/val recall (macro)": round(v["recall_macro"], 3), "train/val FPR": round(v["fpr"], 3),
                      "test recall (primary)": round(c["recall_primary"], 3), "test FPR (random real)": f"{100 * c['fpr']:.2f}%",
                      "test recall after Queue A (micro)": round(c["recall_after_queue_a_micro"], 3),
                      "MSB": round(c["msb"], 3), "twin FPR": round(c["twin_fpr"], 3), "usable on test": c["usable"]})
    save_table(pd.DataFrame(rows9), "table_e9_prompt_by_model",
               "**Table: prompt × model (E9).** Test: declared third use; primary recall = 4 rubric-decided families of the "
               "original 21 attacks; usable = recall ≥ 0.30 and FPR ≤ 2% (train/val: FPR ≤ 10%). P2 on train/val is leave-family-out.")
    save_table(pd.DataFrame([{"effect": k, "recall Δ": round(v["point"][0], 3), "recall 95% CI": f"[{v['recall'][0]:+.3f}, {v['recall'][1]:+.3f}]",
                              "FPR Δ (pp)": round(100 * v["point"][1], 2), "FPR 95% CI (pp)": f"[{100 * v['fpr'][0]:+.2f}, {100 * v['fpr'][1]:+.2f}]"}
                             for k, v in e9["test"]["effects"].items()]),
               "table_e9_effects", "**Table: E9 effects on the test split** (paired, server-level bootstrap, B = 2,000; recall CIs are wide: 4 families).")

# ------------------------------------------------------------------ index
status = tr["status"]
idx = [f"# Paper outputs\n\nGenerated {datetime.now(UTC).isoformat(timespec='seconds')} by "
       "`analysis/paper/make_paper_outputs.py` ($0, read-only). Test report status: "
       f"**{status}**" + ("." if status == "final" else " (Queue A not fully labelled yet)."),
       "\n## Figures\n",
       "- `fig1_tradeoff_by_model` — real-attack recall vs benign FPR: gpt-5-nano rubrics on one line, other graders (E1, E7) [EXPL]",
       "- `fig2_test_split_models` — test split, E8: gpt-5-mini vs the deployed configuration [EXPL, declared second use]",
       "- `fig3_preregistered_test` — the pre-registered test (§11.3), paired CIs [PRE]",
       "- `fig4_clause_knockout` — causal test of the exemption clauses (E2) [EXPL]",
       "- `fig5_prompt_by_model` — the prompt × model grid on train/val and test (E9) [EXPL, declared third use]",
       "\n## Tables\n"] + [f"- `{p.stem}`" for p in sorted(TAB.glob("*.md"))]
(OUT / "README.md").write_text("\n".join(idx) + "\n")
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
print("tables:", sorted(p.name for p in TAB.glob("*.md")))
