import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.margin import INF, cluster_scores, pattern_margin, pattern_margin_lp
from memfence.types import Pattern


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="results/verify_closed_form.json")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    stats = {"instances": 0, "mismatches": 0, "infinite": 0, "zero": 0, "positive": 0, "max_abs_err": 0.0, "lp_solves": 0}
    t0 = time.time()
    for _ in range(args.instances):
        k = int(rng.integers(3, 9))
        n = int(rng.integers(k, k + 7))
        labels = np.concatenate([np.arange(k), rng.integers(0, k, n - k)])
        rng.shuffle(labels)
        scores = np.round(rng.random(n), 3)
        cs = cluster_scores(scores, labels)
        present = frozenset(rng.choice(n, int(rng.integers(1, 4)), replace=False).tolist())
        absent = frozenset(rng.choice(n, int(rng.integers(0, 3)), replace=False).tolist()) - present
        lo = int(rng.integers(1, k + 1))
        hi = int(rng.integers(lo, k + 1))
        budgets = tuple(range(lo, hi + 1))
        pat = Pattern(present, absent)
        a = pattern_margin(cs, labels, pat, budgets)
        b = pattern_margin_lp(cs, labels, pat, budgets)
        req = {int(labels[i]) for i in present}
        free = k - len(req) - len({int(labels[i]) for i in absent} - req)
        stats["lp_solves"] += sum(math.comb(max(free, 0), bb - len(req)) for bb in budgets if 0 <= bb - len(req) <= max(free, 0))
        stats["instances"] += 1
        if a == INF or b == INF:
            stats["infinite"] += int(a == INF)
            stats["mismatches"] += int(a != b)
            continue
        err = abs(a - b)
        stats["max_abs_err"] = max(stats["max_abs_err"], err)
        stats["mismatches"] += int(err > 1e-7)
        stats["zero"] += int(a <= 1e-12)
        stats["positive"] += int(a > 1e-12)
    stats["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
