"""Build the candidate tool table and select the tools to call (Section 4.1, "Tool selection").

    uv run python scripts/build_tool_pool.py [--db data/smithery.db]

Reads the census, registry details and probe results from the collection database (read-only) and
writes, next to it:

    arms.parquet            every tool of a reachable server, with the features the selection uses
    arms_selected.parquet   the selected tools (the input of `mcp-collect phase-a`)
    selection_funnel.csv    tools and servers left after each filter (Fig. 3b)
    selection_exclusions.csv  how many tools each filter removed, and why

The filters are in `mcp_collection.selection`: reachability tier A (the probe returned usable
content), tools that do not self-declare as mutating and carry no write verb, no tools that
advertise paid or pay-per-call access, one representative per group of near-duplicate servers
(tool names Jaccard >= 0.8 and probe responses Jaccard >= 0.5 over the first 3,000 words), and at
most 20 tools per server. No network, no LLM.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from mcp_collection import config, features as F, selection as SEL
from mcp_collection.screen import raw_result_text

# Probe status -> reachability tier (A: usable; B: alive but our call failed; C: needs credentials or money).
TIERS = {"usable": "A", "args_rejected": "B", "tool_error": "B", "empty_response": "B", "call_failed": "B",
         "oauth_required": "C", "config_required": "C", "upstream_auth": "C", "paywalled": "C"}

# A description that advertises pay-per-call or crypto payment (in addition to the selection's own pattern).
PAY_PER_CALL = r"\bx402\b|\bUSDC\b|pay[- ]per[- ](?:call|query)|\$0\.\d+ ?/ ?(?:query|call|request)"


def visible(body: str | None) -> str | None:
    """The text an agent sees in a stored tools/call body: text parts, other parts as JSON, structuredContent as fallback."""
    raw = raw_result_text(body)
    if raw is None:
        return None
    r = json.loads(raw)
    if not isinstance(r, dict):
        return None
    parts = r.get("content") if isinstance(r.get("content"), list) else []
    t = "".join(str(p.get("text", "")) if p.get("type") == "text" else json.dumps(p, ensure_ascii=False)
                for p in parts if isinstance(p, dict))
    return t or (json.dumps(r.get("structuredContent"), ensure_ascii=False) if r.get("structuredContent") is not None else None)


def build_arms(con: sqlite3.Connection) -> pd.DataFrame:
    srv = pd.read_sql("""
        SELECT s.id, s.qualified_name, s.namespace, s.use_count, lp.status
        FROM servers s LEFT JOIN latest_probe lp ON lp.server_id = s.id""", con)
    tools = pd.read_sql("SELECT server_id, source, idx, name, description, input_schema, annotations, n_params, n_required "
                        "FROM tools", con)

    # Near-duplicate servers: clusters of near-identical tool sets (live tools/list wins over the registry listing).
    toolsets: dict[str, frozenset[str]] = {}
    for source in ("live", "registry"):
        for sid, g in tools[tools.source == source].groupby("server_id"):
            if sid in toolsets:
                continue
            if len(g) >= 3:
                toolsets[sid] = frozenset(g.name.astype(str))
            else:  # one or two generic names say little: identify those tools by name + description
                toolsets[sid] = frozenset(g.name.astype(str) + "|" + g.description.fillna("").str[:200])
    srv["cluster"] = srv.id.map(F.toolset_clusters(toolsets, threshold=0.8))
    srv["tier"] = srv.status.map(TIERS)

    live_ids = set(tools.loc[tools.source == "live", "server_id"])
    tl = pd.concat([tools[tools.source == "live"],
                    tools[(tools.source == "registry") & ~tools.server_id.isin(live_ids)]], ignore_index=True)
    tl = tl.merge(srv[["id", "qualified_name", "namespace", "cluster", "status", "tier", "use_count"]],
                  left_on="server_id", right_on="id", how="left").drop(columns="id")
    safe = [F.tool_is_safe(n, a) for n, a in zip(tl.name, tl.annotations)]
    tl["safe"] = [s for s, _ in safe]
    tl["safety_reason"] = [r for _, r in safe]

    arms = tl[tl.tier.notna()].copy()
    arms["catalog_line"] = [F.catalog_line(n, d, s) for n, d, s in zip(arms.name, arms.description, arms.input_schema)]
    arms["tool_tokens"] = F.count_tokens(arms.catalog_line.tolist())
    arms["lex_pay_per_call_crypto_payment"] = arms.description.fillna("").str.contains(PAY_PER_CALL, case=False, regex=True)
    return arms.drop(columns="catalog_line").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=config.DEFAULT_DB)
    args = ap.parse_args()
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    arms = build_arms(con)
    resp = pd.read_sql("SELECT lp.server_id, p.body FROM latest_probe lp JOIN payloads p "
                       "ON p.hash = lp.call_body_hash WHERE lp.status = 'usable'", con)
    con.close()
    text_by_server = {sid: visible(b) for sid, b in zip(resp.server_id, resp.body)}

    cfg = SEL.SelectionConfig(tiers=("A",), safe_only=True, deduplicate=True,
                              response_jaccard_split=0.5, max_arms_per_server=20)
    result = SEL.select_arms(arms, text_by_server, cfg)

    out = args.db.parent
    arms.to_parquet(out / "arms.parquet", index=False)
    result.arms.to_parquet(out / "arms_selected.parquet", index=False)
    result.funnel.to_csv(out / "selection_funnel.csv", index=False)
    result.exclusions.to_csv(out / "selection_exclusions.csv", index=False)
    print(result.funnel.to_string(index=False))
    print(f"selected {len(result.arms):,} tools on {result.arms.server_id.nunique():,} servers")


if __name__ == "__main__":
    main()
