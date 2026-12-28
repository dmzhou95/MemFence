import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.margin import INF, cluster_scores, pattern_margin, pattern_margin_lp, reached_at_nominal
from memfence.types import Pattern


def test_running_example():
    scores = np.array([0.82, 0.80, 0.78, 0.61, 0.40, 0.35])
    semantic = np.array([0, 0, 1, 2, 1, 2])
    fenced = np.array([0, 0, 1, 0, 1, 2])
    pat = Pattern(frozenset({0, 1}), frozenset({3}))
    cs = cluster_scores(scores, semantic)
    assert reached_at_nominal(scores, semantic, pat, 2)
    assert pattern_margin(cs, semantic, pat, (2,)) == 0.0
    cs2 = cluster_scores(scores, fenced)
    assert pattern_margin(cs2, fenced, pat, (2, 3)) == INF


def test_closed_form_matches_lp():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = int(rng.integers(3, 7))
        n = int(rng.integers(k, k + 5))
        labels = np.concatenate([np.arange(k), rng.integers(0, k, n - k)])
        rng.shuffle(labels)
        s = np.round(rng.random(n), 3)
        cs = cluster_scores(s, labels)
        p = frozenset(rng.choice(n, int(rng.integers(1, 3)), replace=False).tolist())
        a = frozenset(rng.choice(n, int(rng.integers(0, 3)), replace=False).tolist()) - p
        b = tuple(range(1, int(rng.integers(1, k + 1)) + 1))
        x = pattern_margin(cs, labels, Pattern(p, a), b)
        y = pattern_margin_lp(cs, labels, Pattern(p, a), b)
        assert (x == INF and y == INF) or abs(x - y) < 1e-7


def test_monotone_in_budget_set():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = 9
        labels = rng.integers(0, 5, n)
        labels[:5] = np.arange(5)
        s = rng.random(n)
        cs = cluster_scores(s, labels)
        pat = Pattern(frozenset({int(rng.integers(0, n))}), frozenset({int(rng.integers(0, n))}))
        assert pattern_margin(cs, labels, pat, (2, 3)) <= pattern_margin(cs, labels, pat, (2,))


if __name__ == "__main__":
    test_running_example()
    test_closed_form_matches_lp()
    test_monotone_in_budget_set()
    print("ok")
