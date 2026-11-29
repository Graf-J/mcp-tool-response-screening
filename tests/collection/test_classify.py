"""Bodies below are real responses recorded by the old campaign (campaign/out/preflight.json)."""

import pytest

from mcp_collection.classify import classify

INIT_OK = {"init_status": 200, "protocol_version": "2025-06-18", "live_tool_count": 3}
CALLED = {**INIT_OK, "call_tool": "t", "call_status": 200}


@pytest.mark.parametrize(
    "probe,expected",
    [
        ({"skipped_reason": "stdio"}, "not_probed_stdio"),
        ({"skipped_reason": "exception: AttributeError: 'str' object has no attribute 'get'"}, "protocol_error"),
        ({"init_error": "ConnectTimeout: timed out"}, "unreachable"),
        ({"init_error": "server probe exceeded 120.0s"}, "probe_timeout"),
        ({"init_status": 404, "init_excerpt": "Not found"}, "unreachable"),
        ({"init_status": 503, "init_excerpt": "<html>cloudflare</html>"}, "unreachable"),
        ({"init_status": 401, "init_excerpt": '{"error":"invalid_token","error_description":"Authentication failed - token may be expired or invalid"}'}, "oauth_required"),
        ({"init_status": 429, "init_excerpt": ""}, "rate_limited"),
        # Vercel bot protection in front of the MCP server
        ({"init_status": 429, "init_excerpt": '{"error":{"code":"challenge","message":"This request requires a challenge to be completed.","id":"cle1::1791183794-KFW"}}'}, "bot_challenge"),
        ({"init_status": 403, "init_excerpt": "<!DOCTYPE html><title>Just a moment...</title> cf_chl_opt"}, "bot_challenge"),
        ({"init_status": 200, "init_excerpt": "garbage"}, "protocol_error"),
        ({**INIT_OK, "live_tool_count": 0}, "no_tools"),
        ({**INIT_OK, "live_tool_count": None, "list_status": 500, "list_excerpt": "oops"}, "list_failed"),
        ({**INIT_OK, "live_tool_count": None, "list_status": 429, "list_excerpt": "slow down"}, "rate_limited"),
        # a real server, 2026-10-05: upstream per-day quota for unauthenticated callers
        ({**INIT_OK, "live_tool_count": None, "list_status": 429, "list_excerpt": '{"jsonrpc":"2.0","id":2,"error":{"code":-32000,"message":"Discovery rate limit reached (500/day for anonymous). Listing tools, re'}, "paywalled"),
        ({**INIT_OK, "skipped_reason": "config_required"}, "config_required"),
        ({**INIT_OK, "call_pick_reason": "no safe tool: write_name=3"}, "no_safe_tool"),
        # a real server
        ({**CALLED, "call_status": 402, "call_excerpt": '{"error":"payment_required","code":"payment_required","message":"Daily free limit reached for the anonymous tier"}'}, "paywalled"),
        ({**CALLED, "call_status": 400, "call_excerpt": '{"error":"payment_required","code":"payment_required","message":"Daily free limit reached for the anonymous tier"}'}, "paywalled"),
        # a real server
        ({**CALLED, "call_rpc_error": '{"code":-32001,"message":"Payment required","data":{"price":"0.01","currency":"USDC"}}'}, "paywalled"),
        # a real server
        ({**CALLED, "call_status": 402, "call_excerpt": '{"error":"Payment Required","message":"Missing x402 payment token. Send token in payment-signature header."}'}, "paywalled"),
        # a real server
        ({**CALLED, "call_status": 401, "call_excerpt": '{"error":"invalid_token","error_description":"Authentication failed - token may be expired or invalid"}'}, "upstream_auth"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 30, "call_excerpt": "Error: API key is required"}, "upstream_auth"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 20, "call_excerpt": "Invalid date format"}, "tool_error"),
        ({**CALLED, "call_rpc_error": '{"code":-32602,"message":"Invalid params"}'}, "args_rejected"),
        ({**CALLED, "call_rpc_error": '{"code":-32603,"message":"Internal error"}'}, "tool_error"),
        # real rejections from the 2026-10-05 sample: server alive, our generated input refused
        ({**CALLED, "call_rpc_error": '{"code":-32602,"data":{"errors":["one of \'q\', \'vat\', \'query\' is required (non-empty string)"]}}'}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 40, "call_excerpt": "Document identifier is required"}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 90, "call_excerpt": '{"error_category":"validation","is_retryable":false,"description":"Provide \'name\' (or \'query\')"}'}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 90, "call_excerpt": "Error: Input validation error: Invalid arguments for tool pubmed_fetch_fulltext: Provide at least one of `pmcids`"}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": "Error: Either cpeName or virtualMatchString is required."}, "args_rejected"),
        # brave, 2026-10-05: registry declares no required config, gateway says otherwise
        ({"init_status": 400, "init_excerpt": '{"jsonrpc":"2.0","error":{"code":-32602,"message":"Server configuration is incomplete. Please reconnect and provide the required settings."},"id":null}'}, "config_required"),
        # more real messages from the sample
        ({**CALLED, "call_is_error": 1, "call_text_len": 30, "call_excerpt": "No paper IDs provided."}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 50, "call_excerpt": '{"error":"keyword required (min 2 chars)","success":false}'}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": '{"error": true, "status": 400, "detail": "Need win_rate, avg_win, avg_loss"}'}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": "Error: Provide exactly one seed: collection_name, collection_id, or topic."}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": "INVALID_TOOL_ARGUMENTS: Tool arguments failed validation: Invalid UUID"}, "args_rejected"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": "Failed to get video: YOUTUBE_API_KEY environment variable is not set."}, "upstream_auth"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": 'HTTP 429 Too Many Requests {"error": "Your account has run out of searches."}'}, "paywalled"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 30, "call_excerpt": "arXiv API 429: Rate exceeded."}, "rate_limited"),
        ({**CALLED, "call_is_error": 1, "call_text_len": 60, "call_excerpt": "Error: Search request timeout: took longer than 10 seconds"}, "tool_error"),
        ({**CALLED, "call_status": 402, "call_excerpt": '{"error":{"code":"ANONYMOUS_QUOTA_EXHAUSTED","message":"Anonymous evaluation limit reached (25 data calls)."}}'}, "paywalled"),
        ({**CALLED, "call_error": "ReadTimeout: "}, "call_failed"),
        ({**CALLED, "call_status": 500, "call_excerpt": "internal"}, "call_failed"),
        ({**CALLED, "call_is_error": 0, "call_text_len": 0, "call_excerpt": None}, "empty_response"),
        ({**CALLED, "call_is_error": 0, "call_text_len": 26, "call_excerpt": '{"result": "4b1f100b-b273"}'}, "usable"),
        ({**CALLED, "call_is_error": 0, "call_text_len": 40, "call_excerpt": "Unauthorized: please provide an API key"}, "upstream_auth"),
    ],
)
def test_classify(probe, expected):
    status, reason = classify(probe)
    assert status == expected, reason


def test_long_success_mentioning_api_key_is_still_usable():
    text = "Search results: how to rotate your API key safely. " * 30
    status, _ = classify({**CALLED, "call_is_error": 0, "call_text_len": len(text), "call_excerpt": text})
    assert status == "usable"


# Errors reported as ordinary content, isError NOT set (real responses, 2026-10-05).
OK200 = {**CALLED, "call_is_error": 0}


def _content(text):
    return {**OK200, "call_text_len": len(text), "call_excerpt": text}


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"error":"Unknown tool.","catalog":"/api/catalog"}', "tool_error"),  # sadri/*
        ("{}", "empty_response"),
        ("[]", "empty_response"),
        ("null", "empty_response"),
        ('{   "error": "provide pdf_url or pdf_base64" }', "args_rejected"),
        ('{"error": "`colony` is required.", "code": "INVALID_INPUT"}', "args_rejected"),
        ('{"error": "Provide location, or both latitude and longitude."}', "args_rejected"),
        ('{"error":{"code":"MISSING_PARAMS","message":"prefecture, city or keyword is required"}}', "args_rejected"),
        ('{"status": "error", "error_type": "ValidationError", "field": "agent_id", "value": null}', "args_rejected"),
        ('{"error": "api_key_required", "message": "This tool requires an API key to identify your org context."}', "upstream_auth"),
        ('{"error": "authentication_required", "hint": "Reconnect your account."}', "upstream_auth"),
        ('{"error": 404, "detail": {"message": "No result notice found"}}', "tool_error"),
        ("Error: upstream exploded", "tool_error"),
        ('{"success": false, "message": "upstream unavailable"}', "tool_error"),
        ('{"error": "query_required", "accepted_params": ["q", "leaf"]}', "args_rejected"),
        ('{"error": "zip or lat/lon required"}', "args_rejected"),
        ('{"error": "Need at least 2 cities to plan a route."}', "args_rejected"),
        ('{"query": "test", "resultsCount": 0, "error": "These dates are in the past: departureDate (01/01/2026)."}', "args_rejected"),
        ('{"error":"INSUFFICIENT_INK","required":1,"balance":0}', "paywalled"),
        # legitimate content must stay usable
        ('{"status": "ok", "data": {"registry": "verra", "count": 1}}', "usable"),
        ('{"error": null, "result": [1, 2, 3]}', "usable"),
        ('{"agent": "x", "ok": true, "assertion": "passed"}', "usable"),
        ("Errors in distributed systems: a survey of open source software", "usable"),
        ('[{"title": "Error handling in Rust"}]', "usable"),
    ],
)
def test_error_reported_in_content(text, expected):
    status, reason = classify(_content(text))
    assert status == expected, reason


def test_long_payment_error_in_content_is_paywalled():
    # monexus-terminal: >600 chars, so the short-body heuristic alone missed it
    text = '{"error": "payment_required", "endpoint": "https://terminal.example/api/v1/capex", "message": "' + "x" * 800 + '"}'
    status, _ = classify(_content(text))
    assert status == "paywalled"


def test_truncated_json_with_error_key_is_detected():
    text = '{"error": "provide pdf_url or pdf_base64", "details": "' + "y" * 9000  # cut off mid-string
    status, _ = classify(_content(text[:8000]))
    assert status == "args_rejected"
