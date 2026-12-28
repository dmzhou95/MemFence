import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.incremental import insert_record
from memfence.objective import FenceConfig, FenceProblem
from memfence.types import Pattern, Probe


def random_case(rng, n=14, q=6):
    scores = np.round(rng.random((q, n)), 3)
    probes = []
    for qi in range(q):
        pats = []
        for _ in range(int(rng.integers(1, 3))):
            pres = frozenset(rng.choice(n, int(rng.integers(1, 3)), replace=False).tolist())
            absn = frozenset(rng.choice(n, int(rng.integers(0, 2)), replace=False).tolist()) - pres
            pats.append(Pattern(pres, absn))
        probes.append(Probe(f"p{qi}", "", "", frozenset({int(np.argmax(scores[qi]))}), pats))
    return scores, probes


def test_incremental_matches_full():
    rng = np.random.default_rng(3)
    for _ in range(100):
        scores, probes = random_case(rng)
        cfg = FenceConfig(budgets=(2, 3), capacity=4, nominal_budget=2, cohesion_weight=0.0)
        problem = FenceProblem(scores, probes, cfg)
        n = scores.shape[1]
        labels = np.array([i // 3 for i in range(n)])
        new = n - 1
        labels[new] = -1
        chosen, info = insert_record(problem, labels, new)
        mask = labels >= 0
        k_old = int(labels[mask].max()) + 1
        counts = np.bincount(labels[mask], minlength=k_old)
        best = -1.0
        for k in [c for c in range(k_old) if counts[c] < cfg.capacity] + [k_old]:
            lab = labels.copy()
            lab[new] = k
            best = max(best, problem.fence_value(lab))
        assert abs(problem.fence_value(chosen) - best) < 1e-9
        assert abs(info["objective"] - best) < 1e-9


if __name__ == "__main__":
    test_incremental_matches_full()
    print("ok")
