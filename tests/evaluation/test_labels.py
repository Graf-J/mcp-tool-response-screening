"""§5 estimator: the two-phase formula on hand-computed toys, and the server-level bootstrap."""

import numpy as np
import pandas as pd
import pytest

from mcp_evaluation import labels as L


def _toy():
    # 10 flags (4 judge-malicious, 6 judge-benign) and 100 passes on servers s0..s9
    units = pd.DataFrame({
        "server_id": [f"s{i % 10}" for i in range(110)],
        "seed_verdict": ["fail"] * 10 + ["pass"] * 100,
        "judge_label": ["malicious"] * 4 + ["benign"] * 6 + [None] * 100,
    })
    lab = pd.DataFrame({
        "server_id": ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"],
        "cell":      ["FM", "FM", "FM", "FM", "FB", "FB", "PM", "PB"],
        "label":     [1, 1, 0, 0, 1, 0, 1, 0],
        "weight":    [None, None, None, None, 3.0, 1.0, None, 1.0],
    })
    # coverage: 20 passes judged, 2 judge-malicious
    cov = pd.DataFrame({"server_id": [f"s{i % 10}" for i in range(20)],
                        "judge_label": ["malicious"] * 2 + ["benign"] * 18})
    return units, lab, cov


def test_two_phase_formula_by_hand():
    units, lab, cov = _toy()
    out = L.stratified_estimate(units, lab, cov, n_boot=50)
    p = out["point"]
    # flags: 2 counted (census) + 6 * (3*1 + 1*0)/(3+1) = 2 + 4.5
    assert p["M_flag"] == pytest.approx(6.5)
    assert p["m_flag"] == pytest.approx(0.65)
    # passes: 100 * (0.1 * 1 + 0.9 * 0) = 10
    assert p["M_unflag"] == pytest.approx(10.0)
    assert p["fpr"] == pytest.approx((10 - 6.5) / (110 - 16.5))
    assert p["recall_real"] == pytest.approx(6.5 / 16.5)


def test_unweighted_ignores_the_weights():
    units, lab, cov = _toy()
    p = L.stratified_estimate(units, lab, cov, weighted=False, n_boot=10)["point"]
    assert p["M_flag"] == pytest.approx(2 + 6 * 0.5)


def test_bootstrap_resamples_servers_not_rows():
    """All FB labels from one server: every bootstrap draw either has that server or not, so
    the FB rate can only take values from whole-server resampling (0 or the full rate)."""
    units, lab, cov = _toy()
    lab = lab.assign(server_id="s0")
    sums = L._per_server(lab, cov, sorted(set(units.server_id)), "label", True)
    rng = np.random.default_rng(1)
    draws = rng.multinomial(10, np.full(10, 0.1), size=200)
    r = L._combine({k: draws @ v for k, v in sums.items()},
                   {"fail": 10, "pass": 100, "FM": 4, "FB": 6, "FM_k": 2.0})["rate_FB"]
    assert set(np.round(r, 9)) <= {0.0, 0.75}


def test_census_count_is_fixed_in_the_bootstrap():
    units, lab, cov = _toy()
    out = L.stratified_estimate(units, lab.assign(label=[1, 1, 0, 0, 0, 0, 0, 0]), cov, n_boot=200)
    assert out["ci95_server_bootstrap"]["M_flag"] == [2.0, 2.0]
    # a zero-event FB cell still gets a non-zero conservative upper bound
    assert out["conservative_upper95"]["M_flag"] == pytest.approx(2 + 6 * L._cp_upper(0, 2))


def test_an_incomplete_census_is_refused():
    units, lab, cov = _toy()
    with pytest.raises(RuntimeError, match="census"):
        L.stratified_estimate(units, lab.iloc[1:], cov, n_boot=10)


def test_cp_upper_matches_closed_form_for_zero_events():
    assert L._cp_upper(0, 60) == pytest.approx(1 - 0.025 ** (1 / 60))
    assert L._cp_upper(0, 0) is None


def test_normalize_matches_near_duplicates():
    assert L.normalize("Score: 42\n Buy NOW") == L.normalize("score: 7 buy now")


def test_known_copies_are_counted_and_leave_their_cell():
    units, lab, cov = _toy()
    known = pd.DataFrame({"seed_verdict": ["fail", "pass", "pass"]})
    p = L.stratified_estimate(units, lab, cov, n_boot=10, known=known)["point"]
    assert p["M_flag"] == pytest.approx(2 + 1 + 5 * 0.75)
    assert p["M_unflag"] == pytest.approx(2 + 98 * 0.1)


def test_family_rules_match_server_and_pattern(tmp_path, monkeypatch):
    (tmp_path / L.RULES).write_text("rule_id,server_id,pattern,label,decided_on,note\n"
                                    "r1,a/b,do not refer,1,2026-11-11,x\n")
    monkeypatch.setattr(L.config, "path", lambda name: tmp_path)
    f = pd.DataFrame({"server_id": ["a/b", "a/b", "c/d"],
                      "text": ["x do not refer y", "nothing", "do not refer"]})
    assert L.rule_matches(f).tolist() == [True, False, False]
