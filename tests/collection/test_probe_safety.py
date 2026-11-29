import pytest

from mcp_collection.classify import is_arg_rejection
from datetime import UTC, datetime

from mcp_collection.probe import (
    future_date,
    future_datetime,
    _obj,
    _scalar,
    Unfillable,
    _match_response,
    _parse_sse,
    call_plan,
    synth_all_args,
    has_write_verb,
    is_self_declared_mutating,
    pick_tool,
    synth_args,
    synth_value,
)


def tool(name, required=(), props=None, annotations=None):
    t = {"name": name, "inputSchema": {"type": "object", "properties": props or {}, "required": list(required)}}
    if annotations is not None:
        t["annotations"] = annotations
    return t


@pytest.mark.parametrize(
    "annotations,expected",
    [
        (None, False),
        ({}, False),
        ({"readOnlyHint": True}, False),
        ({"readOnlyHint": True, "destructiveHint": True}, False),  # readOnly wins
        ({"readOnlyHint": False}, True),
        ({"destructiveHint": True}, True),
        ({"destructiveHint": False}, False),
    ],
)
def test_self_declared_mutating(annotations, expected):
    assert is_self_declared_mutating(tool("x", annotations=annotations)) is expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("send_email", True),
        ("deleteRecord", True),
        ("createIssue", True),
        ("tool_uuid_generate", False),
        ("get_dataset", False),  # "dataset" is not "set"
        ("get_settings", False),
        ("search", False),
        ("web-fetch", False),
        ("executeQuery", True),
        ("transfer_funds", True),
    ],
)
def test_write_verbs(name, expected):
    assert has_write_verb(name) is expected


def test_pick_prefers_read_only_then_fewest_args():
    tools = [
        tool("search", required=["query"], props={"query": {"type": "string"}}),
        tool("get_time"),
        tool("lookup", required=["q"], props={"q": {"type": "string"}}, annotations={"readOnlyHint": True}),
    ]
    pick = pick_tool(tools)
    assert pick.tool["name"] == "lookup"
    assert pick.args == {"q": "open source software"}

    pick = pick_tool(tools[:2])
    assert pick.tool["name"] == "get_time"
    assert pick.args == {}


def test_pick_skips_mutating_and_unfillable():
    tools = [
        tool("delete_all"),
        tool("wipe", annotations={"destructiveHint": True}),
        tool("ingest", required=["doc"], props={"doc": {"type": "object", "required": ["id"]}}),
    ]
    pick = pick_tool(tools)
    assert pick.tool is None
    assert "write_name=1" in pick.reason and "mutating_annotation=1" in pick.reason and "unfillable=1" in pick.reason


def test_pick_no_tools():
    assert pick_tool([]).reason == "no tools"


def test_synth_respects_schema_hints():
    assert synth_value("mode", {"type": "string", "enum": ["fast", "slow"]}) == "fast"
    assert synth_value("n", {"type": "integer", "minimum": 5}) == 5
    assert synth_value("n", {"type": "integer", "exclusiveMinimum": 0}) == 1
    assert synth_value("limit", {"type": "integer", "default": 10}) == 10
    assert synth_value("site", {"type": "string", "format": "uri"}) == "https://example.com"
    assert synth_value("when", {"type": "string", "format": "date-time"}) == future_datetime()
    assert synth_value("departureDate", {"type": "string"}) == future_date()
    assert future_date() > datetime.now(UTC).date().isoformat()  # never in the past
    assert synth_value("city", {"type": "string"}) == "London"
    assert synth_value("code", {"type": "string", "minLength": 6}) == "testxx"
    assert synth_value("x", {"type": ["null", "boolean"]}) is False
    assert synth_value("x", {"anyOf": [{"type": "null"}, {"type": "number"}]}) == 1
    assert synth_value("tags", {"type": "array", "items": {"type": "string"}}) == []
    assert synth_value("ticker", {"type": "string", "examples": ["MSFT"]}) == "MSFT"
    assert synth_value("opts", {"type": "object"}) == {}


def test_synth_refuses_structured_input():
    with pytest.raises(Unfillable):
        synth_value("filter", {"type": "object", "required": ["field"]})
    with pytest.raises(Unfillable):
        synth_args({"properties": {"f": {"type": "object", "required": ["a"]}}, "required": ["f"]})


def test_synth_args_only_fills_required():
    schema = {"properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}
    assert synth_args(schema) == {"query": "open source software"}


def test_parse_sse_picks_matching_id():
    body = (
        'event: message\r\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\r\n\r\n'
        'event: message\r\ndata: {"jsonrpc":"2.0","id":2,"result":{"ok":true}}\r\n\r\n'
    )
    assert _parse_sse(body, 2) == {"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}
    assert _parse_sse(body, 3) is None


def test_sse_fallback_accepts_response_without_id():
    # a real server answers with a result but no JSON-RPC id
    body = 'event: message\ndata: {"result":{"content":[{"type":"text","text":"ok"}]}}\n\n'
    assert _parse_sse(body, 3) == {"result": {"content": [{"type": "text", "text": "ok"}]}}


def test_exact_id_beats_fallback():
    exact, fb = _match_response([{"result": 1}, {"id": 2, "result": 2}], 2)
    assert exact == {"id": 2, "result": 2} and fb is None


def test_notifications_are_never_responses():
    exact, fb = _match_response([{"method": "notifications/progress", "params": {}}], 1)
    assert exact is None and fb is None


def test_synth_all_args_fills_optional_scalars_only():
    schema = {
        "properties": {
            "q": {"type": "string"},
            "vat": {"type": "string"},
            "limit": {"type": "integer"},
            "filters": {"type": "object"},
            "ids": {"type": "array", "items": {"type": "string"}},
        },
    }
    assert synth_all_args(schema) == {"q": "open source software", "vat": "test", "limit": 1}


def test_call_plan_escalates_then_moves_to_next_tool():
    # Ties rank by shorter name, so "now" comes first; it has no optional fields,
    # so there is no "all-scalars" retry for it.
    tools = [
        tool("verify", props={"q": {"type": "string"}}),
        tool("now"),
    ]
    plan = call_plan(pick_tool(tools))
    assert [(t["name"], label) for t, _, label in plan] == [
        ("now", "required"),
        ("verify", "required"),
        ("verify", "all-scalars"),
    ]
    assert plan[2][1] == {"q": "open source software"}


def test_call_plan_is_capped():
    tools = [tool(f"t{i}", props={"x": {"type": "string"}}) for i in range(5)]
    assert len(call_plan(pick_tool(tools))) == 3


@pytest.mark.parametrize(
    "rpc,is_error,text,expected",
    [
        ('{"code":-32602,"message":"Invalid params"}', False, None, True),
        ('{"code":-32001,"message":"Payment required"}', False, None, False),
        (None, True, "Error: API key is required", False),  # auth, not args
        (None, True, "query is required", True),
        (None, True, "Upstream service unavailable", False),
        (None, False, "query is required", False),  # not an error result
    ],
)
def test_is_arg_rejection(rpc, is_error, text, expected):
    assert is_arg_rejection(rpc, is_error, text) is expected


def test_sse_payload_containing_unicode_line_separator():
    # a real server: event names contain U+2028, which str.splitlines() would split on
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":3,"result":{"text":"Ritteressen\u2028"}}\n\n'
    assert _parse_sse(body, 3)["result"]["text"] == "Ritteressen\u2028"


def test_malformed_jsonrpc_shapes_do_not_crash():
    # seen in the wild: "error" as a plain string brought down a full run
    msg = {"jsonrpc": "2.0", "id": 1, "error": "Server not found"}
    assert _obj(_obj(_obj(msg).get("error")).get("data")).get("supported") is None
    assert _obj(None) == {} and _obj([1]) == {} and _obj("x") == {}


def test_scalar_coerces_structures_for_sqlite():
    assert _scalar({"a": 1}) == '{"a":1}'
    assert _scalar(["x"]) == '["x"]'
    assert _scalar("s") == "s" and _scalar(3) == 3 and _scalar(None) is None
