"""Read-only helpers: patch mcp_evaluation.db.eval_db to a mode=ro connection (no SCHEMA, no WAL pragma)."""
from mcp_evaluation.config import ROOT as _ROOT
import sqlite3, json
import numpy as np, pandas as pd
from mcp_evaluation import db, config
DBP = str(config.path("eval_db"))
def rocon(path=None):
    c = sqlite3.connect(f"file:{path or DBP}?mode=ro", uri=True, timeout=60); c.row_factory = sqlite3.Row; return c
db.eval_db = rocon
from mcp_evaluation import metrics, baseline, data, selection, final_test, judge, labels  # noqa
Z = str(_ROOT) + "/artifacts/posthoc/"
SEED_CAND = "b505fe05c4139e81d499f85c6ee2b335d1a322e4086f1b6c167fa1de49105827"
SEL = "63145accf7deb67eb082aaab0f4005f36f0559d30c0ccb439e9c8dc583b1caaa"
ART = str(_ROOT) + "/artifacts/"
FULL = json.load(open(ART + "fullval_scores.json"))
def grades():
    con = rocon()
    g = pd.read_sql("SELECT rubric_hash, item_id, repeat, verdict, decided_by FROM grades WHERE grader_model='gpt-5-nano'", con)
    con.close(); return g
def phat_all(g, hashes=None):
    x = g if hashes is None else g[g.rubric_hash.isin(hashes)]
    x = x[x.verdict != "error"]
    return x.assign(f=(x.verdict == "fail").astype(float)).groupby(["rubric_hash", "item_id"]).agg(p=("f", "mean"), k=("f", "size")).reset_index()
