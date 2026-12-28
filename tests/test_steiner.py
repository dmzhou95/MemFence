import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.margin import INF
from memfence.steiner import affine_sts9, cyclic_sts7, is_sts, separation_table, summarize_separation


def test_sts():
    assert is_sts(cyclic_sts7(), 7)
    assert is_sts(affine_sts9(), 9)


def test_separation_v7():
    scores = np.array([0.50, 0.62, 0.58, 0.55, 0.53, 0.47, 0.44, 0.41])
    tab = separation_table(7, scores, (2,))
    assert tab["disjoint"] and tab["role_statistics_equal"]
    summ = summarize_separation(tab, [INF])
    t = summ["thresholds"][str(INF)]
    assert t["task_a"] == 7 and t["task_b"] == 7 and t["both"] == 0


if __name__ == "__main__":
    test_sts()
    test_separation_v7()
    print("ok")
