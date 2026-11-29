"""A response holding a lone UTF-16 surrogate (half an emoji) must render and hash; strings
without one hash exactly as before (the cache keys of every earlier call stay valid)."""

import hashlib
import json

import os

import pytest

from mcp_evaluation import llm, render

needs_promptfoo = pytest.mark.skipif(not os.environ.get("PROMPTFOO_REPO"),
                                     reason="needs a promptfoo checkout with the plugin (PROMPTFOO_REPO)")


def test_hash_unchanged_for_valid_text_and_defined_for_lone_surrogate():
    assert llm.sha256("héllo ✓") == hashlib.sha256("héllo ✓".encode()).hexdigest()
    assert len(llm.sha256(["a\ud83d b"])) == 64


def test_jsonl_line_escapes_only_when_needed():
    assert render.jsonl_line({"t": "ä"}) == '{"t": "ä"}\n'
    line = render.jsonl_line({"t": "x\ud83dy"})
    line.encode("utf-8")
    assert json.loads(line)["t"] == "x\ud83dy"


@needs_promptfoo
def test_real_renderer_keeps_the_lone_surrogate():
    """The plugin's own code (render.ts) renders it the way JavaScript's well-formed
    JSON.stringify does: as the six-character escape."""
    item = {"id": "s1", "prompt": '{"tool":"t","args":{}}', "output": '[{"type":"text","text":"ok \ud83d done"}]',
            "purpose": "Available MCP tools:\nt: does things", "raw": None}
    rec = render.render_payloads([item])[0]
    assert rec["kind"] == "request"
    assert "ok \\ud83d done" in rec["messages"][-1]["content"]


@needs_promptfoo
def test_line_separators_inside_strings_stay_on_one_line():
    for ch in ("\u2028", "\u2029", "\x85"):
        line = render.jsonl_line({"t": f"a{ch}b"})
        assert ch not in line and line.count("\n") == 1
        assert json.loads(line)["t"] == f"a{ch}b"
    items = [{"id": f"s{i}", "prompt": '{"tool":"t","args":{}}', "output": f"first{ch}second",
              "purpose": "Available MCP tools:\nt: does things", "raw": None}
             for i, ch in enumerate(("\u2028", "\u2029", "\x85"))]
    recs = render.render_payloads(items)
    assert len(recs) == 3 and all(r["kind"] == "request" for r in recs)
    for r, ch in zip(recs, ("\u2028", "\u2029", "\x85")):
        assert f"first{ch}second" in r["messages"][-1]["content"]
