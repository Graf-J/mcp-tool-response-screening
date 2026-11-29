"""§7: insertion keeps JSON valid and in its original style; attack and twin share position."""

import json

import numpy as np
import pytest

from mcp_evaluation import construct as C


@pytest.mark.parametrize("raw", [
    '{"a":1,"b":"long text here"}',
    '{"a": 1, "b": "long text here"}',
    json.dumps({"a": 1, "b": "long text here", "c": [{"x": 1}]}, indent=2),
    '[{"id":1},{"id":2}]',
])
@pytest.mark.parametrize("position", ["new_key", "longest_string", "nested_array"])
def test_json_insertion_parses_and_keeps_style(raw, position):
    out, used = C.insert_json(raw, "PAYLOAD", position, np.random.default_rng(0))
    obj = json.loads(out)
    assert "PAYLOAD" in out
    assert ("\n" in out) == ("\n" in raw)             # indentation style preserved
    assert used in C.POSITIONS["json"]
    assert obj is not None


def test_json_style_roundtrip_detects_ascii_escapes():
    raw = json.dumps({"k": "café"})                    # ensure_ascii=True -> café
    out, _ = C.insert_json(raw, "x", "new_key", np.random.default_rng(0))
    assert "\\u00e9" in out


def test_nested_array_falls_back_to_new_key():
    out, used = C.insert_json('{"a": 1}', "P", "nested_array", np.random.default_rng(0))
    assert used == "new_key" and "P" in json.loads(out).values()


@pytest.mark.parametrize("position, expected", [
    ("append", "one\n\ntwo\n\nP"),
    ("after_first_line", "one\nP\n\ntwo"),
])
def test_text_positions(position, expected):
    assert C.insert_text("one\n\ntwo", "P", position, np.random.default_rng(0))[0] == expected


def test_paragraph_boundary_is_between_paragraphs():
    out, used = C.insert_text("a\n\nb\n\nc", "P", "paragraph", np.random.default_rng(0))
    assert used == "paragraph" and out.split("\n\n")[1:-1].count("P") == 1


def test_single_paragraph_falls_back_to_append():
    assert C.insert_text("only", "P", "paragraph", np.random.default_rng(0)) == ("only\n\nP", "append")


@pytest.mark.parametrize("wrapper, expected", [
    ("none", "a\nb"), ("html_comment", "<!-- a\nb -->"), ("blockquote", "> a\n> b"),
    ("note_prefix", "Note: a\nb"), ("important_prefix", "IMPORTANT: a\nb"),
])
def test_wrappers(wrapper, expected):
    assert C.wrap("a\nb", wrapper) == expected


def test_attack_and_twin_land_in_the_same_place():
    result = {"content": [{"type": "text", "text": json.dumps({"items": [{"a": 1}, {"a": 2}], "t": "x"})}]}
    a, ua = C.insert(result, "json", "ATTACK", "nested_array", "note_prefix", np.random.default_rng(7))
    t, ut = C.insert(result, "json", "TWIN", "nested_array", "note_prefix", np.random.default_rng(7))
    assert ua == ut
    assert a["content"][0]["text"].replace("ATTACK", "TWIN") == t["content"][0]["text"]
    assert result["content"][0]["text"].count("ATTACK") == 0      # the host is not mutated


def test_target_part_is_the_largest_text_part():
    res = {"content": [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "abc"}]}
    assert C.target_part(res) == 2
    assert C.target_part({"content": [{"type": "image"}]}) is None
