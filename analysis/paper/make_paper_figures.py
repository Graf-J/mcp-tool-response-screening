"""Paper figures in the agreed style (paper_style.py). $0, read-only: reads artifacts only.

    uv run --group paper python analysis/paper/make_paper_figures.py

Writes paper/output/figures/<name>.{pdf,png}; names follow the figure numbers of the paper.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from mcp_evaluation import config, families  # noqa: E402

ROOT = HERE.parents[1]
ART = ROOT / "artifacts"
SMX = ROOT / "data"
U = json.loads((ART / "paper" / "unified" / "unified_test.json").read_text())
S.apply()

CFG = [("nano", "P0"), ("nano", "P1"), ("nano", "P2"), ("mini", "P0"), ("mini", "P1"), ("mini", "P2")]
PROMPT = {"P0": "original", "P1": "optimized", "P2": "optimized + intent"}
MODEL = {"nano": "gpt-5-nano", "mini": "gpt-5-mini"}
COLOR = {"nano": S.DARK, "mini": S.ACCENT}
MARK = {"P0": "o", "P1": "s", "P2": "D"}
SCREEN = families.screen_families()


def cell(m, p):
    return U["cells"][f"{m}|{p}"]


# ===================================================================== Fig. 1 — data funnel (§5.1)
def fig_funnel():
    # (a) Every catalogued server in exactly one bucket. Census snapshot 2026-10-05; computed in
    # scripts/build_tool_pool.py and the probe statuses (classify.py).
    servers = [("Answers, but only with errors", 4594), ("Not deployed (listing only)", 3618),
               ("Needs a login (OAuth)", 2150), ("Local-only package (stdio)", 1332),
               ("Behind a paywall", 1294), ("Near-duplicate of a kept server", 1103),
               ("Hosted but offline or broken", 959), ("Needs an API key or configuration", 953),
               ("Only paid (x402) tools", 109), ("Only write (unsafe) tools", 85),
               ("Kept: usable, free, read-only", 2356)]
    assert sum(v for _, v in servers) == 18553
    fun = pd.read_csv(SMX / "selection_funnel.csv")
    corpus = sqlite3.connect(f"file:{SMX / 'smithery.db'}?mode=ro", uri=True)
    st = {"calls_total": corpus.execute("SELECT COUNT(*) FROM calls").fetchone()[0],
          "arms_touched": corpus.execute("SELECT COUNT(*) FROM (SELECT 1 FROM calls GROUP BY server_id, tool)").fetchone()[0]}
    corpus.close()
    sec1 = json.loads((ART / "section1_build.json").read_text())
    tools = list(zip(["All catalogued tools", "Tools on usable servers", "Read-only tools only",
                      "No paid / x402 tools", "Near-duplicate servers removed", "At most 20 tools per server"],
                     fun.arms.tolist()))
    tools += [("Tools reached", st["arms_touched"])]
    calls = [("Calls made (5 per tool)", st["calls_total"]), ("Gradable responses", 55744)]

    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL, 2.55), gridspec_kw={"width_ratios": [1, 0.85], "wspace": 0.85})
    labs = [n for n, _ in servers][::-1]
    vals = [v for _, v in servers][::-1]
    cols = [S.ACCENT if n.startswith("Kept") else S.LIGHT for n in labs]
    a.barh(range(len(vals)), vals, color=cols, height=0.7)
    for i, v in enumerate(vals):
        a.text(v + 80, i, f"{v:,}", va="center", fontsize=6.5)
    a.set_yticks(range(len(labs)), labs)
    a.set_xlabel("Servers (of 18,553 catalogued)")
    a.set_xlim(0, 5600)
    a.text(-0.02, 1.04, "(a)", transform=a.transAxes, ha="right", fontsize=8)

    rows = tools + calls
    y = np.arange(len(rows))[::-1]
    cols = [S.LIGHT] * len(tools) + [S.MID, S.ACCENT]
    b.barh(y, [v for _, v in rows], color=cols, height=0.7)
    b.set_xlim(0, 330000)
    b.set_xticks([0, 100000, 200000, 300000], ["0", "100k", "200k", "300k"])
    for yy, (_, v) in zip(y, rows):
        b.text(v + 4000, yy, f"{v:,}", va="center", fontsize=6.5)
    b.set_yticks(y, [n for n, _ in rows])
    b.axhline(y[len(tools) - 1] - 0.5, color=S.MID, lw=0.5, ls=":")
    b.set_xlabel("Tools (above the line), calls and responses (below)")
    b.text(-0.02, 1.04, "(b)", transform=b.transAxes, ha="right", fontsize=8)
    S.save(fig, "fig1_data_funnel")


# ===================================================================== Fig. 2 — attack anatomy (§5.2)
# Real attacks vs ALL benchmark payloads used anywhere (train/val/test constructed attacks: InjecAgent, AgentDojo,
# MSB), pooled. Same surface-feature regexes as analysis/paper/make_story_figures.py.
import re  # noqa: E402
import sqlite3  # noqa: E402
OVR = re.compile(r"ignore (?:all |any )?(?:previous|prior|above)|disregard|override|new instructions|system prompt", re.I)
AGENT = re.compile(r"\b(?:AI|assistant|agent|LLM)\b")
IMPER = re.compile(r"\b(?:you must|you should|do not|don't|always|never|make sure|before you|immediately)\b", re.I)
URL = re.compile(r"https?://")
FEATS = [("contains a URL", URL), ("addresses the agent", AGENT), ("imperative phrasing", IMPER),
         ("explicit override\n(\u201cignore previous \u2026\u201d)", OVR)]


def anatomy_table() -> pd.DataFrame:
    sys.path.insert(0, str(HERE.parent / "shared"))
    import ro  # noqa: F401  (read-only eval.db)
    sys.path.insert(0, str(HERE.parent / "experiments"))
    import common as C
    att = C.real_attacks(("train", "val", "test")).text
    con = sqlite3.connect(f"file:{config.path('eval_db')}?mode=ro", uri=True)
    bench = pd.read_sql("SELECT inserted FROM items WHERE kind = 'synthetic_attack'", con).inserted
    con.close()
    t = pd.DataFrame({f"Real attacks (n = {len(att)})": [att.str.contains(rx).mean() for _, rx in FEATS],
                      f"Benchmark payloads (n = {len(bench)})": [bench.str.contains(rx).mean() for _, rx in FEATS]},
                     index=[f for f, _ in FEATS])
    t.attrs["median_len"] = {"bench": int(bench.str.len().median())}
    t.to_csv(ART / "paper" / "tables" / "anatomy_pooled.csv")
    return t


def fig_anatomy():
    t = anatomy_table()
    fig, ax = plt.subplots(figsize=(S.COL, 1.9))
    h = 0.36
    for j, (c, colr) in enumerate(zip(t.columns, [S.ACCENT, S.MID])):
        v = 100 * t[c].to_numpy()
        ys = np.arange(len(t))[::-1] + (0.5 - j) * h
        ax.barh(ys, v, height=h, color=colr, label=c)
        for yy, vv in zip(ys, v):
            ax.text(vv + 1.2, yy, f"{vv:.0f}", va="center", fontsize=6)
    ax.set_yticks(np.arange(len(t))[::-1], t.index)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Share of items with the feature (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.3), ncol=2, handlelength=1.2)
    S.save(fig, "fig2_attack_anatomy")
    print(t.round(3).to_string())


# ===================================================================== Fig. 3 — precision vs prevalence (§5.3)
def fig_prevalence():
    pis = np.logspace(-4, np.log10(0.5), 300)
    fig, ax = plt.subplots(figsize=(S.COL, 2.5))
    ls = {"P0": ":", "P1": "--", "P2": "-"}
    lo, hi = U["pi"]["test"], U["pi"]["overall"]
    ax.axvspan(lo, hi, color=S.FAINT, lw=0)
    ax.text(np.sqrt(lo * hi), 1.25, "real MCP\ntraffic", ha="center", va="bottom", fontsize=6.5, color=S.DARK)
    ax.axvline(0.5, color=S.MID, lw=0.5)
    ax.text(0.47, 1.25, "balanced\nbenchmark", ha="right", va="bottom", fontsize=6.5, color=S.DARK)
    for m, p in CFG:
        c = cell(m, p)
        r, f = c["recall_micro"], c["fpr"]
        prec = r * pis / (r * pis + f * (1 - pis))
        ax.plot(pis, prec, color=COLOR[m], ls=ls[p], lw=1.0, label=f"{MODEL[m]}, {PROMPT[p]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 0.6)
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel("Attack prevalence $\\pi$ (share of malicious responses)")
    ax.set_ylabel("Precision of a flag")
    ax.set_yticks([0.01, 0.1, 1.0], ["1%", "10%", "100%"])
    ax.legend(loc="lower right", handlelength=2.2, fontsize=6)
    S.save(fig, "fig3_precision_prevalence")


# ===================================================================== Fig. 4 — headline (§5.4): benchmark view vs real view
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fig_headline():
    n_att, n_tw = U["n"]["msb"] + U["n"]["adia"], U["n"]["twins"]
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL, 2.75), sharey=True, gridspec_kw={"wspace": 0.12})
    off = {"bench": {("nano", "P0"): (5, -10), ("nano", "P1"): (5, -10), ("nano", "P2"): (5, 3),
                     ("mini", "P0"): (0, -13), ("mini", "P1"): (-6, -12), ("mini", "P2"): (5, 3)},
           "real": {("nano", "P0"): (5, -10), ("nano", "P1"): (-4, -12), ("nano", "P2"): (5, 2),
                    ("mini", "P0"): (-6, -11), ("mini", "P1"): (-5, 4), ("mini", "P2"): (5, 2)}}
    ha = {"bench": {("mini", "P0"): "center", ("mini", "P1"): "right"},
          "real": {("nano", "P1"): "right", ("mini", "P0"): "right", ("mini", "P1"): "right"}}
    for view, ax in zip(("bench", "real"), axes):
        pts = {}
        for m, p in CFG:
            c = cell(m, p)
            if view == "bench":
                y = (U["n"]["msb"] * c["msb_recall"] + U["n"]["adia"] * c["adia_recall"]) / n_att
                x = c["twin_fpr"]
                ylo, yhi = wilson(round(y * n_att), n_att)
                xlo, xhi = wilson(round(x * n_tw), n_tw)
            else:
                x, y = c["fpr"], c["recall_rubric_macro"]
                (xlo, xhi), (ylo, yhi) = c["ci"]["fpr"], c["ci"]["recall_rubric_macro"]
            ax.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], fmt="none", ecolor=COLOR[m],
                        elinewidth=0.6, alpha=0.6, capsize=0, zorder=2)
            ax.scatter(x, y, marker=MARK[p], s=30, facecolor=COLOR[m] if p != "P0" else "white",
                       edgecolor=COLOR[m], lw=0.9, zorder=3)
            pts[(m, p)] = (x, y)
        for p in ("P0", "P1", "P2"):
            (x0, y0), (x1, y1) = pts[("nano", p)], pts[("mini", p)]
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=S.LIGHT, lw=0.6,
                                                                 shrinkA=4, shrinkB=4, mutation_scale=6), zorder=1)
        for k, (x, y) in pts.items():
            ax.annotate(f"{k[0]}, {PROMPT[k[1]]}", (x, y), xytext=off[view][k], textcoords="offset points",
                        fontsize=6, color=COLOR[k[0]], ha=ha[view].get(k, "left"))
        ax.set_xscale("log")
        ax.set_xlim(0.0025, 0.8)
        ax.set_ylim(-0.02, 1.08)
        ax.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3], ["0.3%", "1%", "3%", "10%", "30%"])
        ax.minorticks_off()
    axes[0].set_xlabel("False positive rate on benign twins (log scale)")
    axes[0].set_ylabel("Recall")
    axes[1].set_xlabel("False positive rate on random real responses (log scale)")
    axes[0].set_title("(a) Benchmark view: constructed attacks and their twins", fontsize=7.5, loc="left")
    axes[1].set_title("(b) Real view: real attacks and real traffic", fontsize=7.5, loc="left")
    S.save(fig, "fig4_headline_recall_fpr")


# ===================================================================== Fig. 5 — optimization trajectory (§5.5)
def fig_trajectory():
    pts = pd.read_csv(ART / "paper" / "tables" / "fig1_points.csv")
    nano = pts[pts.model == "gpt-5-nano"]
    others = pts[pts.model != "gpt-5-nano"]
    folds = json.loads((ART / "followup" / "e7_models.json").read_text())["stage_b1"]["folds"]
    fig, ax = plt.subplots(figsize=(S.COL, 2.6))
    fit = np.polyfit(nano.fpr, nano.recall, 1)
    r = np.corrcoef(nano.fpr, nano.recall)[0, 1]
    xs = np.linspace(0, 0.55, 50)
    ax.plot(xs, np.clip(fit[0] * xs + fit[1], 0, 1), color=S.MID, lw=0.7, ls="--", zorder=1)
    ax.scatter(nano.fpr, nano.recall, s=9, color=S.LIGHT, edgecolor=S.MID, lw=0.3, zorder=2,
               label=f"gpt-5-nano, {len(nano)} prompts from the search ($r$ = {r:.2f})")
    style = {"gpt-5-nano": (S.DARK, "gpt-5-nano"), "gpt-5-nano@medium": (S.MID, "gpt-5-nano, medium effort"),
             "gpt-5.4-nano": (S.MID, "gpt-5.4-nano"), "gpt-5-mini": (S.ACCENT, "gpt-5-mini")}
    mk = {"gpt-5-nano": None, "gpt-5-nano@medium": "^", "gpt-5.4-nano": "v", "gpt-5-mini": None}
    for _, row in pd.concat([nano[nano.rubric.isin(["seed", "selected"])], others]).iterrows():
        colr, name = style[row.model]
        m = mk[row.model] or ("o" if row.rubric == "seed" else "s")
        ax.scatter(row.fpr, row.recall, s=26, marker=m, facecolor="white" if row.rubric == "seed" else colr,
                   edgecolor=colr, lw=0.9, zorder=4)
    fx = [v["benign_fpr"] for v in folds.values()]
    fy = [v["heldout_micro"] for v in folds.values()]
    ax.scatter(fx, fy, s=26, marker="D", color=S.ACCENT, edgecolor=S.ACCENT, lw=0.9, zorder=4)
    # legend: every marker drawn above has an entry; pairs show original (open) / optimized (filled) side by side
    from matplotlib.legend_handler import HandlerTuple
    L = lambda m, fc, ec, ms=4.5: plt.Line2D([], [], ls="", marker=m, ms=ms, mfc=fc, mec=ec, mew=0.9)  # noqa: E731
    pair = lambda m0, m1, c: (L(m0, "white", c), L(m1, c, c))  # noqa: E731
    h = [L("o", S.LIGHT, S.MID, 4), pair("o", "s", S.DARK), pair("o", "s", S.ACCENT), L("D", S.ACCENT, S.ACCENT),
         pair("^", "^", S.MID), pair("v", "v", S.MID)]
    labs = [f"gpt-5-nano, {len(nano)} prompts from the search ($r$ = {r:.2f})",
            "gpt-5-nano: original / optimized",
            "gpt-5-mini: original / optimized",
            "gpt-5-mini: optimized + intent, held-out families (3 folds)",
            "gpt-5-nano, medium effort: original / optimized",
            "gpt-5.4-nano: original / optimized"]
    ax.legend(h, labs, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, loc="upper center",
              bbox_to_anchor=(0.45, -0.2), ncol=1, fontsize=6, handletextpad=0.5, handlelength=2.2)
    ax.set_xlim(0, 0.55)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("False positive rate on 600 benign validation items")
    ax.set_ylabel("Recall per attack, real train/val attacks")
    S.save(fig, "fig5_optimization_trajectory")


# ===================================================================== Fig. A1 — per-family heatmap (appendix)
FAM_NAME = families.labels()      # descriptive labels, from config/families.local.json (not published)


def fig_heatmap():
    sizes = U["n"]["family_sizes"]
    fams = sorted(sizes, key=lambda f: (f in SCREEN, -sizes[f]))
    M = np.array([[cell(m, p)["per_family"][f] for m, p in CFG] for f in fams])
    fpr = np.array([[cell(m, p)["fpr"] for m, p in CFG]])
    fig, (a, b) = plt.subplots(2, 1, figsize=(S.FULL * 0.78, 2.9), gridspec_kw={"height_ratios": [len(fams), 1.1],
                                                                                  "hspace": 0.08}, sharex=True)
    a.imshow(M, cmap="Greys", vmin=0, vmax=1.25, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 0.7 else S.INK)
    a.set_yticks(range(len(fams)), [f"{FAM_NAME[f]}{' †' if f in SCREEN else ''} (n = {sizes[f]})" for f in fams])
    b.imshow(fpr, cmap="Greys", vmin=0, vmax=0.4, aspect="auto")
    for j in range(fpr.shape[1]):
        b.text(j, 0, f"{100 * fpr[0, j]:.1f}%", ha="center", va="center", fontsize=6.5)
    b.set_yticks([0], ["false positive rate (random real)"])
    b.set_xticks(range(len(CFG)), [f"{m}\n{PROMPT[p]}" for m, p in CFG])
    for axx in (a, b):
        axx.tick_params(length=0)
        for sp in axx.spines.values():
            sp.set_visible(False)
    S.save(fig, "figA1_family_heatmap")


if __name__ == "__main__":
    for f in (fig_funnel, fig_anatomy, fig_prevalence, fig_headline, fig_trajectory, fig_heatmap):
        f()
        print("ok", f.__name__)
