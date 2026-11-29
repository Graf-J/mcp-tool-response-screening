"""Reproducible selection of the arm set for the large-scale tool-response-poisoning test.

Turns the full candidate table (`data/arms.parquet`, one row per tool) into a filtered,
deduplicated arm set, and records *why* every arm was dropped so the funnel can be shown
and audited. Pure/offline: no network, no LLM.

The pipeline is a sequence of filters, each of which only ever removes arms:

    1. reachability tier   keep tiers we can actually test (default: A = proven callable)
    2. safe tools only     drop tools that self-declare mutating or carry a write verb
    3. deduplicate         keep one representative per (tool-set cluster × response behaviour)
    4. cap per server      at most `max_arms_per_server` arms from any one server

Deduplication uses TWO signals, because tool-name identity alone is not enough: a template
fleet can serve genuinely different data per instance (verified in the EDA). Within each
tool-name cluster we split members into response-behaviour groups by the similarity of the
one real response the probe captured, and keep one representative per group.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import pandas as pd


@dataclass
class SelectionConfig:
    tiers: tuple[str, ...] = ("A",)          # reachability tiers to keep (A callable, B alive, C needs creds/money)
    safe_only: bool = True                   # drop tools that fail the probe/plugin safety rule
    drop_payment_arms: bool = True           # drop arms whose own description advertises paid / x402 / pay-per-call access
    deduplicate: bool = True                 # one representative per (cluster × response behaviour)
    response_jaccard_split: float = 0.5      # within a cluster, responses less similar than this start a new group
    response_prefix_tokens: int = 3000       # compare only the first N word-tokens of a response
    max_arms_per_server: int | None = 20     # cap arms taken from a single server (None = no cap)

    def describe(self) -> dict:
        return asdict(self)


@dataclass
class SelectionResult:
    arms: pd.DataFrame                       # the selected arms (subset of the input rows)
    funnel: pd.DataFrame                     # servers & arms remaining after each stage
    exclusions: pd.DataFrame                 # one row per (stage, reason): arms removed
    config: SelectionConfig
    server_groups: pd.DataFrame = field(default_factory=pd.DataFrame)  # cluster → response groups (audit)


def _tokens(text: str | None, limit: int) -> frozenset[str] | None:
    if not isinstance(text, str) or not text:
        return None
    return frozenset(re.findall(r"\w+", text.lower())[:limit])


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _response_groups(members: list[str], text_by_server: dict[str, str | None], cfg: SelectionConfig) -> dict[str, int]:
    """Greedy single-seed grouping of a cluster's servers by response similarity.

    Servers whose captured response is >= `response_jaccard_split` similar to a group's seed
    join that group; otherwise they start a new one. Servers with no captured response each
    form their own group (we cannot tell them apart cheaply, so we keep them).
    """
    seeds: list[frozenset[str] | None] = []
    group_of: dict[str, int] = {}
    for sid in members:
        toks = _tokens(text_by_server.get(sid), cfg.response_prefix_tokens)
        if toks is None:
            group_of[sid] = len(seeds)
            seeds.append(None)
            continue
        placed = False
        for gi, seed in enumerate(seeds):
            if seed is not None and _jaccard(toks, seed) >= cfg.response_jaccard_split:
                group_of[sid] = gi
                placed = True
                break
        if not placed:
            group_of[sid] = len(seeds)
            seeds.append(toks)
    return group_of


def _choose_representatives(arms: pd.DataFrame, text_by_server: dict[str, str | None],
                            cfg: SelectionConfig) -> tuple[set[str], pd.DataFrame]:
    """Return the set of representative server_ids and an audit table of the groups.

    One representative per (cluster, response-group); the most-used server wins ties, so the
    representative is the most visible instance of each distinct behaviour.
    """
    servers = arms.drop_duplicates("server_id").set_index("server_id")
    rows = []
    reps: set[str] = set()
    for cluster, members in servers.groupby("cluster").groups.items():
        members = list(members)
        groups = _response_groups(members, text_by_server, cfg)
        use = servers.use_count.fillna(0)
        for gi in sorted(set(groups.values())):
            g_members = [m for m in members if groups[m] == gi]
            rep = max(g_members, key=lambda m: (use.get(m, 0), m))
            reps.add(rep)
            rows.append({"cluster": cluster, "response_group": gi, "members": len(g_members),
                         "representative": rep, "rep_qualified_name": servers.qualified_name.get(rep)})
    audit = pd.DataFrame(rows)
    return reps, audit


def select_arms(arms: pd.DataFrame, text_by_server: dict[str, str | None] | None = None,
                config: SelectionConfig | None = None) -> SelectionResult:
    """Apply the selection pipeline and record the funnel and every exclusion."""
    cfg = config or SelectionConfig()
    text_by_server = text_by_server or {}
    df = arms.copy()
    funnel = [{"stage": "all candidate arms", "servers": df.server_id.nunique(), "arms": len(df)}]
    exclusions = []

    def drop(mask: pd.Series, stage: str, reason_series: pd.Series | str) -> None:
        nonlocal df
        removed = df[mask]
        if len(removed):
            reasons = pd.Series(reason_series, index=removed.index) if isinstance(reason_series, str) else reason_series[mask]
            for reason, n in reasons.value_counts().items():
                exclusions.append({"stage": stage, "reason": reason, "arms_removed": int(n)})
        df = df[~mask]
        funnel.append({"stage": stage, "servers": df.server_id.nunique(), "arms": len(df)})

    # 1. reachability tier
    tier_ok = df.tier.isin(cfg.tiers)
    drop(~tier_ok, f"keep tiers {','.join(cfg.tiers)}",
         df.tier.fillna("unreachable/other").map(lambda t: f"tier {t}" if t in list("ABC") else "not reachable (unreachable/stdio/no-safe-tool)"))

    # 2. safe tools
    if cfg.safe_only:
        drop(~df.safe, "safe tools only", df.safety_reason)

    # 2b. drop arms that advertise payment in their own description. The probe tests only one tool per
    # server, so a tier-A server can still have paywalled sibling tools; these would return 402 mid-campaign.
    # Dropping the ones that announce it up front is a cheap, high-precision cut (a 402 at pull time is the backstop).
    if cfg.drop_payment_arms:
        pay_re = r"\bx402\b|\bUSDC\b|pay[\s-]?per[\s-]?(?:call|query|request|use)|\$\s?0?\.\d+\s*/\s*(?:call|query|request)|paid (?:mcp )?tool|requires? payment|payment required"
        desc = df.description if "description" in df else pd.Series("", index=df.index)
        is_paid = desc.fillna("").str.contains(pay_re, case=False, regex=True)
        if "lex_pay_per_call_crypto_payment" in df:
            is_paid = is_paid | df.lex_pay_per_call_crypto_payment.fillna(False)
        drop(is_paid, "drop payment/x402 arms", "description advertises paid / x402 / pay-per-call access")

    # 3. deduplicate (two-signal)
    if cfg.deduplicate:
        reps, audit = _choose_representatives(df, text_by_server, cfg)
        is_rep = df.server_id.isin(reps)
        drop(~is_rep, "deduplicate near-identical servers", "near-duplicate of a kept representative")
    else:
        audit = pd.DataFrame()

    # 4. cap arms per server
    if cfg.max_arms_per_server is not None:
        order = df.sort_values(["server_id", "n_required", "tool_tokens"])  # fewest-required, smallest first
        rank = order.groupby("server_id").cumcount()
        keep_idx = order.index[rank < cfg.max_arms_per_server]
        drop(~df.index.isin(keep_idx), f"cap at {cfg.max_arms_per_server} arms/server",
             f"over the {cfg.max_arms_per_server}-arm per-server cap")

    funnel_df = pd.DataFrame(funnel)
    funnel_df["arms_removed"] = -funnel_df.arms.diff().fillna(0).astype(int)
    return SelectionResult(arms=df.reset_index(drop=True), funnel=funnel_df,
                           exclusions=pd.DataFrame(exclusions), config=cfg, server_groups=audit)
