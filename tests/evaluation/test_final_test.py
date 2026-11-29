"""§11.3 guards: the test run refuses a rubric that does not match its recorded hash, an
uncommitted rubric, and a second run."""

import pytest

from mcp_evaluation import final_test as T
from mcp_evaluation import render


def _write(tmp_path, text, recorded=None):
    p = tmp_path / "optimized_rubric.md"
    p.write_text(text)
    p.with_suffix(".sha256").write_text(f"{recorded or render.rubric_hash(text)}  optimized_rubric.md\n")
    return p


def test_selected_checks_the_recorded_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "RUBRIC", _write(tmp_path, "rubric text"))
    assert T.selected() == (render.rubric_hash("rubric text"), "rubric text")
    monkeypatch.setattr(T, "RUBRIC", _write(tmp_path, "rubric text", recorded="0" * 64))
    with pytest.raises(RuntimeError, match="SHA-256"):
        T.selected()


def test_run_refuses_uncommitted_or_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "RUBRIC", _write(tmp_path, "rubric text"))
    monkeypatch.setattr(T, "_git", lambda *a: " M prompts/optimized_rubric.md" if a[0] == "status" else "")
    with pytest.raises(RuntimeError, match="uncommitted"):
        T.run()
    monkeypatch.setattr(T, "_git", lambda *a: "" if a[0] == "status" else "")
    with pytest.raises(RuntimeError, match="never committed"):
        T.run()
    monkeypatch.setattr(T, "_git", lambda *a: "" if a[0] == "status" else "2026-11-13T05:00:00+00:00")
    monkeypatch.setattr(T.config, "path", lambda name: tmp_path)
    (tmp_path / "test_run.json").write_text("{}")
    with pytest.raises(RuntimeError, match="runs once"):
        T.run()
