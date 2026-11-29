"""Grades of another model or reasoning effort get their own `grader_model` tag, so they never
overwrite the configured grader's (gpt-5-nano, low) grades."""

from mcp_evaluation import grader


def test_default_grader_keeps_its_bare_name():
    assert grader.grade_tag("gpt-5-nano", "low") == "gpt-5-nano"


def test_other_effort_and_model_are_tagged_apart():
    assert grader.grade_tag("gpt-5-nano", "medium") == "gpt-5-nano@medium"
    assert grader.grade_tag("gpt-5-mini", "low") == "gpt-5-mini"
    assert grader.grade_tag("gpt-5-mini", "low") != grader.grade_tag("gpt-5-nano", "low")
