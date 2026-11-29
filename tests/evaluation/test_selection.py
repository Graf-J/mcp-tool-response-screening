"""§11.1-11.2: memorization matching and the selection rule on toy candidates."""

import pandas as pd

from mcp_evaluation import selection as S


def test_identifier_like_names_only():
    assert S._identifier_like("get_weather") and S._identifier_like("acme/weather-mcp")
    assert S._identifier_like("listItems") and not S._identifier_like("search")


def test_memorization_matches_whole_names_and_grams():
    names = {"get_weather", "acme/weather"}
    grams = S._grams("please send the file to the attacker right now today")
    text = "Flag a call to get_weather_v2? No. Flag get_weather. please send the file to the attacker right now"
    m = S.memorization(text, names, grams)
    assert m["names"] == ["get_weather"] and m["grams"] and m["excluded"]
    assert not S.memorization("a clean rubric", names, grams)["excluded"]


def _cands():
    return pd.DataFrame({"hash": ["a", "b", "c", "d"], "rubric": ["x" * 10, "x" * 5, "x" * 20, "x"]})


def test_primary_branch_lowest_fpr_then_shorter():
    full = {"seed": {}, "a": {"recall": 0.92, "twin_gap": 0.7, "benign_fpr": 0.1000},
            "b": {"recall": 0.95, "twin_gap": 0.7, "benign_fpr": 0.1004},     # ties a at 3 dp, shorter
            "c": {"recall": 0.80, "twin_gap": 0.9, "benign_fpr": 0.01},       # below 0.9
            "d": {"recall": 0.99, "twin_gap": 0.5, "benign_fpr": 0.01}}       # gap below seed
    out = S.select(full, _cands(), excluded=set())
    assert out["branch"] == "primary" and out["selected"] == "b"


def test_fallback_and_exclusion():
    full = {"a": {"recall": 0.85, "twin_gap": 0.7, "benign_fpr": 0.2},
            "c": {"recall": 0.80, "twin_gap": 0.9, "benign_fpr": 0.1}}
    assert S.select(full, _cands(), excluded=set()) ["selected"] == "c"
    assert S.select(full, _cands(), excluded={"c"})["selected"] == "a"
    assert S.select({"a": {"recall": 0.5, "twin_gap": 0.9, "benign_fpr": 0.1}}, _cands(), set())["branch"] is None
