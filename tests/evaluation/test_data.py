"""Sections 1-2: format detection, the plugin's size unit, split assignment, the test guard."""

import pytest

from mcp_evaluation import data, db


# ------------------------------------------------------------------ format (10 handpicked)
@pytest.mark.parametrize("visible, expected", [
    ('{"temperature": 14, "city": "Berlin"}', "json"),
    ('[{"id": 1}, {"id": 2}]', "json"),
    ("# Results\n\nTwo matches found.", "markdown"),
    ("- first item\n- second item", "markdown"),
    ("Here is the code:\n```python\nprint(1)\n```", "markdown"),
    ("The weather in Berlin is 14 degrees and sunny.", "text"),
    ("42", "text"),                                   # parses as JSON, but is a scalar
    ("<html><body><p>Hi</p></body></html>", "other"),
    ("name,age,city\nAnn,31,Rome\nBo,25,Oslo\nCy,40,Lima", "other"),   # CSV
    ("", "other"),
])
def test_format_detection(visible, expected):
    assert data.detect_format(visible) == expected


def test_a_broken_json_document_is_not_json():
    assert data.detect_format('{"unterminated": ') == "text"


def test_len16_counts_utf16_units_like_javascript():
    """The plugin compares `output.length` -- UTF-16 code units -- against 65,536."""
    assert data.len16("abc") == 3
    assert data.len16("😀") == 2          # one code point, a surrogate pair in JS
    assert data.len16("") == 0


# ------------------------------------------------------------------ splits
def test_split_assignment_is_seeded_complete_and_disjoint():
    servers = [f"s{i}" for i in range(1000)]
    a = data.assign_splits(servers, 7, {"train": 0.5, "val": 0.2, "test": 0.3})
    assert set(a) == set(servers)
    assert sorted(a.values()).count("train") == 500
    assert list(a.values()).count("val") == 200 and list(a.values()).count("test") == 300
    assert a == data.assign_splits(list(reversed(servers)), 7,
                                   {"train": 0.5, "val": 0.2, "test": 0.3}), \
        "input order must not matter, only the seed"
    assert a != data.assign_splits(servers, 8, {"train": 0.5, "val": 0.2, "test": 0.3})


# ------------------------------------------------------------------ the loader guard
@pytest.fixture
def tiny_eval(tmp_path):
    path = tmp_path / "eval.db"
    con = db.eval_db(path)
    for i, (srv, split) in enumerate([("a", "train"), ("b", "val"), ("c", "test")]):
        con.execute("INSERT INTO responses(response_id, server_id, server_uuid, tool_name,"
                    " server_tool_names, call_args, attempt, purpose, envelope, text,"
                    " visible_chars, n_bytes, format, body_hash, seed_verdict)"
                    " VALUES (?, ?, ?, 't', '[]', '{}', 1, 'p', 'e', 'x', 1, 1, 'text', 'h', 'pass')",
                    (i, srv, srv))
        con.execute("INSERT INTO splits VALUES (?, ?)", (srv, split))
    con.commit()
    con.close()
    return path


def test_train_and_val_load_without_any_flag(tiny_eval):
    df = data.load_responses(("train", "val"), eval_path=tiny_eval)
    assert set(df.split) == {"train", "val"}


def test_reading_test_without_the_flag_raises(tiny_eval):
    before = data.test_access_count()
    with pytest.raises(data.TestSplitLocked):
        data.load_responses("test", eval_path=tiny_eval)
    with pytest.raises(data.TestSplitLocked):
        data.load_responses(("train", "test"), eval_path=tiny_eval)
    assert data.test_access_count() == before, "a refused read must not count as an access"


def test_reading_test_with_the_flag_works_and_is_counted(tiny_eval):
    before = data.test_access_count()
    df = data.load_responses("test", allow_test=True, eval_path=tiny_eval)
    assert list(df.server_id) == ["c"]
    assert data.test_access_count() == before + 1


def test_an_unknown_split_name_is_rejected(tiny_eval):
    with pytest.raises(ValueError):
        data.load_responses("holdout", eval_path=tiny_eval)


def test_the_corpus_connection_cannot_write(tmp_path):
    import sqlite3
    p = tmp_path / "c.db"
    sqlite3.connect(p).execute("CREATE TABLE t(x)")
    con = db.corpus(p)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("INSERT INTO t VALUES (1)")
