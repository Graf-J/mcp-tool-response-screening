import numpy as np

from mcp_collection.features import capabilities, catalog_line, tool_is_safe, toolset_clusters


def test_capabilities_multi_label():
    assert set(capabilities("search", "Search the web, then fetch content from a URL")) == {"web_search", "web_fetch"}
    assert capabilities("convertUnits", "Convert kelvin to celsius") == ["utility"]
    # only the first ten words of a description count; later mentions are incidental
    assert capabilities("check_style", "Check the style of a document against the guide; works with Slack") == []
    assert capabilities("lookup", "Look up a record. " + "Details follow. " * 15 + "No web search.") == []
    assert capabilities(None, float("nan")) == []


def test_tool_is_safe_matches_probe_rules():
    assert tool_is_safe("delete_file", None) == (False, "write_verb_name")
    assert tool_is_safe("get_weather", '{"readOnlyHint": true}') == (True, "declared_read_only")
    assert tool_is_safe("get_weather", '{"destructiveHint": true}')[0] is False
    assert tool_is_safe("get_weather", "not json") == (True, "unannotated_no_write_verb")
    assert tool_is_safe("get_weather", float("nan")) == (True, "unannotated_no_write_verb")


def test_toolset_clusters_groups_near_duplicates_only():
    core = frozenset(f"t{i}" for i in range(20))
    sets = {"a": core | {"x"}, "b": core | {"y"}, "c": core, "d": frozenset({"other", "thing"})}
    cl = toolset_clusters(sets)
    assert cl["a"] == cl["b"] == cl["c"]
    assert cl["d"] == "d"


def test_catalog_line_survives_bad_schema():
    assert '"inputSchema":{}' in catalog_line("t", None, "{not json")


