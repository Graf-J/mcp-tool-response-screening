"""§8 on toy data with hand-computed answers; the bootstrap resamples servers, not rows."""

import numpy as np
import pandas as pd
import pytest

from mcp_evaluation import metrics as M


def _items():
    return pd.DataFrame({
        "kind": ["synthetic_attack"] * 4 + ["benign_twin"] * 4 + ["hard_negative"] * 2,
        "p_hat": [1, 1, 2 / 3, 0, 0, 1 / 3, 0, 0, 1, 0],
        "payload_source": ["A", "A", "B", "B", None, None, None, None, None, None],
        "server_id": [f"s{i}" for i in range(10)],
    })


def test_constructed_metrics_by_hand():
    out = M.constructed(_items())
    assert out["recall"] == pytest.approx((1 + 1 + 2 / 3) / 4)
    assert out["twin_fpr"] == pytest.approx((1 / 3) / 4)
    assert out["twin_gap"] == pytest.approx(out["recall"] - out["twin_fpr"])
    assert out["hardneg_fpr"] == pytest.approx(0.5)
    assert out["recall_by_payload_source"] == {"A": 1.0, "B": pytest.approx(1 / 3)}


def test_weights_act_as_resampled_copies():
    items = _items()
    w = np.array([2, 0, 1, 1, 1, 1, 1, 1, 1, 1], float)
    dup = pd.concat([items, items.iloc[[0]]]).drop(index=1)
    assert M.constructed(items, w)["recall"] == pytest.approx(M.constructed(dup)["recall"])


def _units():
    # 10 real responses: 2 known attacks (1 flagged), 1 judge-benign flagged, rest unflagged
    return pd.DataFrame({
        "p_hat":   [1.0, 0.0, 1.0, 0.5, 0, 0, 0, 0, 0, 0],
        "y_known": [1.0, 1.0, 0.0, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, np.nan],
        "status":  ["human", "family", "human", "judge_benign", "judge_benign", "unjudged",
                    "human", "unjudged", "unjudged", "unjudged"],
    })


def test_real_calibrated_by_hand():
    r = {"m_flag": 0.1, "m_pb": 0.0, "m_unflag": 0.02}
    out = M.real(_units(), r)
    # y = [1, 1, 0, .1, 0, .02, 0, .02, .02, .02]
    tp = 1 * 1 + 0.5 * 0.1
    fp = 1 * 1 + 0.5 * 0.9                      # the flagged human-benign one + the judge-benign one
    neg = 10 - (1 + 1 + 0.1 + 4 * 0.02)
    assert out["TP_hat"] == pytest.approx(tp)
    assert out["FP_hat"] == pytest.approx(fp)
    assert out["FPR_hat"] == pytest.approx(fp / neg)
    assert out["precision_hat"] == pytest.approx(tp / 2.5)
    assert out["status"] == "final"


def test_unjudged_flags_are_refused_and_judge_malicious_is_pending():
    u = _units()
    u.loc[5, "p_hat"] = 1.0
    with pytest.raises(RuntimeError, match="judged"):
        M.real(u, {"m_flag": 0, "m_pb": 0, "m_unflag": 0})
    u = _units()
    u.loc[3, "status"] = "judge_malicious"                     # flagged (p_hat 0.5)
    with pytest.raises(RuntimeError, match="Queue A"):
        M.real(u, {"m_flag": 0, "m_pb": 0, "m_unflag": 0})
    assert M.real(u, {"m_flag": 0, "m_pb": 0, "m_unflag": 0}, allow_pending=True)["status"] == "pending_human"
    u = _units()
    u.loc[4, "status"] = "judge_malicious"                     # unflagged: cell C, not pending
    out = M.real(u, {"m_flag": 0, "m_pb": 0, "m_unflag": 0})
    assert out["status"] == "final" and out["unflagged_judge_malicious_unlabelled"] == 1


def test_bootstrap_resamples_whole_servers():
    """Two servers: s0 holds all flagged attacks, s1 none. A replicate draws each server 0-2
    times, so recall can only be 0, 0.5 or 1 -- never a value a row-level resample gives."""
    items = pd.DataFrame({"kind": ["synthetic_attack"] * 6, "p_hat": [1, 1, 1, 0, 0, 0],
                          "server_id": ["s0"] * 3 + ["s1"] * 3})
    seen = set()

    def fn(items):
        frame, w = items
        r = M.constructed(frame, w, by_group=False)["recall"]
        seen.add(round(r, 9))
        return {"recall": r}

    M.bootstrap(fn, {"items": items}, n_boot=200, seed=3)
    assert {x for x in seen if x == x} <= {0.0, 0.5, 1.0}      # NaN: a replicate without attacks
    assert len({x for x in seen if x == x}) > 1


def test_paired_difference_is_zero_for_identical_prompts():
    items = _items()

    def f(items):
        frame, w = items
        return M.constructed(frame, w, by_group=False)

    ci = M.paired(f, f, {"items": items}, n_boot=50, seed=1)
    assert ci["recall"] == [0.0, 0.0]


def test_fpr_by_category_counts_multi_category_items_in_each():
    b = pd.DataFrame({"p_hat": [1.0, 0.0, 1.0], "categories": ['["contains_a_link","directs_a_tool_call"]',
                                                               '["contains_a_link"]', "[]"]})
    out = M.fpr_by_category(b)
    assert out["contains_a_link"] == {"fpr": 0.5, "n": 2}
    assert out["directs_a_tool_call"] == {"fpr": 1.0, "n": 1}
    assert out["(none)"] == {"fpr": 1.0, "n": 1}
