import numpy as np

from triage.evaluate import category_coverage_at_k, lift_at_k, precision_at_k, recall_at_k
from triage.scoring import combine


def test_topk_metrics():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0])
    assert precision_at_k(y, s, 2) == 0.5
    assert np.isclose(recall_at_k(y, s, 3), 2 / 3)
    assert np.isclose(lift_at_k(y, s, 1), 1 / 0.3)


def test_category_coverage():
    y = np.array([1, 1, 0, 1])
    s = np.array([0.9, 0.1, 0.5, 0.8])
    cat = np.array(["a", "b", "a", "c"])
    assert np.isclose(category_coverage_at_k(y, s, cat, 2), 2 / 3)


def test_combine_is_rank_based():
    a = np.array([1, 2, 3])
    b = np.array([300, 200, 100])  # skala beda, urutan terbalik
    assert np.allclose(combine({"a": a, "b": b}), [2 / 3, 2 / 3, 2 / 3])
