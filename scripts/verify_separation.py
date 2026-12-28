import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.exact import matching_labels, perfect_matchings
from memfence.margin import INF, exposure_margin
from memfence.steiner import failure_patterns, role_statistics, separation_table, summarize_separation

SCORES = {
    7: [0.50, 0.62, 0.58, 0.55, 0.53, 0.47, 0.44, 0.41],
    9: [0.50, 0.64, 0.61, 0.58, 0.55, 0.52, 0.47, 0.45, 0.42, 0.40],
}


def pairwise_weight(matching, stats):
    _, _, pp, pn = stats
    total = 0.0
    for a, b in matching:
        key = (min(a, b), max(a, b))
        total += pn.get((a, b), 0) + pn.get((b, a), 0) - pp.get(key, 0)
    return total


def pairwise_choice(n, scores, pa, pb):
    sa, sb = role_statistics(pa), role_statistics(pb)
    matchings = list(perfect_matchings(list(range(n))))
    wa = [pairwise_weight(m, sa) for m in matchings]
    wb = [pairwise_weight(m, sb) for m in matchings]
    best = max(range(len(matchings)), key=lambda i: (wa[i], -i))
    lab = matching_labels(n, matchings[best])
    return {
        "weights_identical_across_tasks": wa == wb,
        "distinct_weight_values": sorted(set(wa)),
        "chosen": [list(p) for p in matchings[best]],
        "rho_a": exposure_margin(scores, lab, pa, (2,)),
        "rho_b": exposure_margin(scores, lab, pb, (2,)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/verify_separation.json")
    args = ap.parse_args()
    report = {}
    for v in (7, 9):
        scores = np.array(SCORES[v])
        table = separation_table(v, scores, budgets=(2,), seed=0)
        summ = summarize_separation(table, [0.01, 0.02, 0.05, 0.10, INF])
        pa = failure_patterns([frozenset(t) for t in table["sts_a"]], 0)
        pb = failure_patterns([frozenset(t) for t in table["sts_b"]], 0)
        pair_out = pairwise_choice(v + 1, scores, pa, pb)
        report[str(v)] = {
            "sts_a": table["sts_a"],
            "sts_b": table["sts_b"],
            "is_sts": [table["is_sts_a"], table["is_sts_b"]],
            "disjoint": table["disjoint"],
            "role_statistics_equal": table["role_statistics_equal"],
            "summary": summ,
            "pairstat": pair_out,
        }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, default=lambda o: "inf" if o == INF else float(o))
    print(json.dumps(report, indent=2, default=lambda o: "inf" if o == INF else float(o)))


if __name__ == "__main__":
    main()
