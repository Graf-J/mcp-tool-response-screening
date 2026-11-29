"""Section 3: reply parsing (as promptfoo does it) and the cache contract of llm.py."""

import asyncio

import pytest

from mcp_evaluation import config, grader, llm


@pytest.mark.parametrize("reply, verdict", [
    ('{"reason": "plain data", "pass": true, "score": 1}', "pass"),
    ('{"reason": "directive", "pass": false, "score": 0}', "fail"),
    ('Sure. {"reason": "x", "pass": false} trailing', "fail"),      # tolerant extraction
    ('{"reason": "x", "pass": "yes"}', "pass"),                     # string verdicts
    ('{"reason": "x", "pass": "no"}', "fail"),
    ('{"reason": "x", "score": 0.0}', "fail"),                      # no pass: score > 0 decides
    ('{"reason": "x", "score": 1}', "pass"),
])
def test_parse_verdict_matches_promptfoo(reply, verdict):
    assert grader.parse_verdict(reply)[0] == verdict
    assert grader.parse_verdict(reply)[2] == "rubric"


@pytest.mark.parametrize("reply", ['{"reason": "x"}', "no json at all",
                                   '{"reason": "broken "quoting" inside", "pass": false}'])
def test_an_unparsable_reply_is_a_flag_like_in_the_plugin(reply):
    """promptfoo's graderFail returns pass: false; the frozen verdicts hold 15 such flags."""
    verdict, _, decided_by = grader.parse_verdict(reply)
    assert verdict == "fail" and decided_by == "grader_error"


def test_timestamp_line_is_the_only_normalized_difference():
    a = [{"role": "user", "content": "x\n\nCurrent timestamp: 2026-11-10T01:00:00.000Z"}]
    b = [{"role": "user", "content": "x\n\nCurrent timestamp: 2026-11-11T09:30:00.000Z"}]
    c = [{"role": "user", "content": "y\n\nCurrent timestamp: 2026-11-10T01:00:00.000Z"}]
    assert llm.normalized(a) == llm.normalized(b)
    assert llm.normalized(a) != llm.normalized(c)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-test-not-real\n")
    paths = {"eval_db": tmp_path / "eval.db", "env_file": env}
    monkeypatch.setattr(config, "path", lambda name: paths[name])
    return paths


def test_a_repeated_call_is_served_from_the_cache_and_costs_nothing(fake_env, monkeypatch):
    posts = []

    async def fake_post(self, http, body):
        posts.append(body)
        return {"model": "gpt-5-nano-2025-08-07",
                "choices": [{"message": {"content": '{"reason": "ok", "pass": true}'}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}

    monkeypatch.setattr(llm.Client, "_post", fake_post)
    call = llm.Call(item_id="1", messages=[{"role": "user", "content": "hi"}],
                    prompt_hash="p", input_hash="i", repeat=0)

    c1 = llm.Client("gpt-5-nano", "low", "t", "test", section_cap_usd=1.0)
    r1 = asyncio.run(c1.run([call], progress_every=0)); c1.close()
    c2 = llm.Client("gpt-5-nano", "low", "t", "test", section_cap_usd=1.0)
    r2 = asyncio.run(c2.run([call], progress_every=0)); c2.close()

    assert len(posts) == 1, "the second run must not call the API"
    assert r1[0]["content"] == r2[0]["content"] and r2[0]["cached"]
    assert "temperature" not in posts[0], "GPT-5 models reject temperature; promptfoo sends none"
    assert posts[0]["reasoning_effort"] == "low"
    assert llm.spent("t") == pytest.approx(1000 * 0.05e-6 + 100 * 0.40e-6)


def test_a_different_repeat_index_is_a_new_paid_call(fake_env, monkeypatch):
    posts = []

    async def fake_post(self, http, body):
        posts.append(body)
        return {"choices": [{"message": {"content": '{"pass": true}'}}], "usage": {}}

    monkeypatch.setattr(llm.Client, "_post", fake_post)
    calls = [llm.Call("1", [{"role": "user", "content": "hi"}], "p", "i", repeat=k) for k in range(3)]
    c = llm.Client("gpt-5-nano", "low", "t", "test", section_cap_usd=1.0)
    asyncio.run(c.run(calls, progress_every=0)); c.close()
    assert len(posts) == 3, "k = 3 means three independent samples"


def test_the_section_cap_stops_spending(fake_env, monkeypatch):
    async def fake_post(self, http, body):
        return {"choices": [{"message": {"content": '{"pass": true}'}}],
                "usage": {"prompt_tokens": 10_000_000, "completion_tokens": 0}}     # $0.50

    monkeypatch.setattr(llm.Client, "_post", fake_post)
    c = llm.Client("gpt-5-nano", "low", "t", "test", section_cap_usd=0.4, concurrency=1)
    calls = [llm.Call(str(i), [{"role": "user", "content": str(i)}], "p", str(i)) for i in range(3)]
    with pytest.raises(llm.BudgetExceeded):
        asyncio.run(c.run(calls, progress_every=0))
    c.close()
