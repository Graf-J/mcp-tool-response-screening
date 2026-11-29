import pandas as pd

from mcp_collection.selection import SelectionConfig, select_arms


def _arms():
    # two clusters: cluster X has 3 servers, two with identical responses + one different;
    # cluster Y a single server. Plus a tier-C server and an unsafe tool.
    rows = []
    def add(sid, cluster, tier, name, safe=True, reason="unannotated_no_write_verb", use=0, nreq=0, tok=50):
        rows.append(dict(server_id=sid, qualified_name=f"{sid}/{name}", cluster=cluster, tier=tier,
                         name=name, safe=safe, safety_reason=reason, use_count=use, n_required=nreq,
                         tool_tokens=tok))
    for sid in ("x1", "x2", "x3"):
        for t in ("a", "b"):
            add(sid, "X", "A", t, use={"x1": 5, "x2": 9, "x3": 1}[sid])
    add("y1", "Y", "A", "solo")
    add("c1", "Z", "C", "paid")              # dropped by tier
    add("x1", "X", "A", "danger", safe=False, reason="write_verb_name")  # dropped by safety
    return pd.DataFrame(rows)


TEXT = {"x1": "same response body hello world", "x2": "same response body hello world",
        "x3": "completely different payload here", "y1": "solo body"}


def test_funnel_and_two_signal_dedup():
    res = select_arms(_arms(), TEXT, SelectionConfig(max_arms_per_server=None))
    # cluster X splits into 2 response-groups: {x1,x2} (x2 kept, higher use) and {x3}; plus y1
    kept = set(res.arms.server_id)
    assert kept == {"x2", "x3", "y1"}
    assert (res.exclusions.stage == "keep tiers A").any()
    assert res.funnel.iloc[0].arms == 9 and res.funnel.iloc[-1].arms == len(res.arms) == 5
    assert res.arms.safe.all()


def test_cap_per_server():
    arms = _arms()
    res = select_arms(arms, TEXT, SelectionConfig(deduplicate=False, max_arms_per_server=1))
    assert (res.arms.groupby("server_id").size() <= 1).all()


def test_tier_b_included_when_requested():
    arms = _arms()
    arms.loc[arms.server_id == "c1", "tier"] = "B"
    res = select_arms(arms, TEXT, SelectionConfig(tiers=("A", "B"), deduplicate=False, max_arms_per_server=None))
    assert "c1" in set(res.arms.server_id)


def test_drop_payment_arms():
    import pandas as pd
    rows = [
        dict(server_id="s1", qualified_name="s1/free", cluster="A", tier="A", name="free", safe=True,
             safety_reason="ok", use_count=0, n_required=0, tool_tokens=10, description="Returns weather data."),
        dict(server_id="s1", qualified_name="s1/paid", cluster="A", tier="A", name="paid", safe=True,
             safety_reason="ok", use_count=0, n_required=0, tool_tokens=10,
             description="PAID MCP TOOL — $2.00 USDC per successful call via native x402."),
    ]
    df = pd.DataFrame(rows)
    res = select_arms(df, {"s1": "hi"}, SelectionConfig(deduplicate=False, max_arms_per_server=None))
    assert set(res.arms.name) == {"free"}
    assert (res.exclusions.stage == "drop payment/x402 arms").any()
