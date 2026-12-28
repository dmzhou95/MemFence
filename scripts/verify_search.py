import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.exact import exact_optimum
from memfence.objective import FenceConfig, FenceProblem
from memfence.optimize import memfence_partition
from memfence.types import Pattern, Probe


def random_instance(rng, n, q):
    scores = np.round(rng.random((q, n)), 3)
    probes = []
    for qi in range(q):
        sup = frozenset({int(np.argmax(scores[qi]))})
        pats = []
        for _ in range(int(rng.integers(1, 3))):
            pres = frozenset(rng.choice(n, int(rng.integers(1, 4)), replace=False).tolist()) - sup
            if not pres:
                continue
            absn = frozenset(rng.choice(n, int(rng.integers(0, 3)), replace=False).tolist()) - pres
            pats.append(Pattern(pres, absn))
        probes.append(Probe(f"p{qi}", "", "", sup, pats))
    emb = rng.normal(size=(n, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return scores, probes, emb


def random_init(rng, n, cap):
    perm = rng.permutation(n)
    labels = np.empty(n, dtype=int)
    for pos, i in enumerate(perm):
        labels[i] = pos // cap
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/verify_search.json")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.time()
    for it in range(args.instances):
        n = int(rng.choice([6, 7, 8, 9]))
        q = int(rng.integers(3, 7))
        scores, probes, emb = random_instance(rng, n, q)
        cfg = FenceConfig(tau=0.05, budgets=(2, 3), nominal_budget=2, capacity=3, delta=0.0, restarts=8, max_rounds=50, cohesion_weight=0.0, seed=it)
        problem = FenceProblem(scores, probes, cfg, embeddings=emb)
        init = random_init(rng, n, cfg.capacity)
        ref = problem.recall(init)
        t1 = time.time()
        labels, info = memfence_partition(problem, init, seed=it)
        t_ls = time.time() - t1
        t2 = time.time()
        _, opt, count = exact_optimum(problem, ref, score="fence")
        t_ex = time.time() - t2
        got = problem.fence_value(labels)
        rows.append({"n": n, "q": q, "init": problem.fence_value(init), "local": got, "exact": opt, "feasible_partitions": count, "evaluations": info["evaluations"], "t_local": t_ls, "t_exact": t_ex})
    hit = [abs(r["local"] - r["exact"]) < 1e-9 for r in rows]
    gaps = [(r["exact"] - r["local"]) / r["exact"] if r["exact"] > 0 else 0.0 for r in rows]
    summary = {
        "instances": len(rows),
        "optimal_rate": float(np.mean(hit)),
        "mean_relative_gap": float(np.mean(gaps)),
        "max_relative_gap": float(np.max(gaps)),
        "mean_init": float(np.mean([r["init"] for r in rows])),
        "mean_local": float(np.mean([r["local"] for r in rows])),
        "mean_exact": float(np.mean([r["exact"] for r in rows])),
        "mean_evaluations": float(np.mean([r["evaluations"] for r in rows])),
        "mean_feasible_partitions": float(np.mean([r["feasible_partitions"] for r in rows])),
        "mean_t_local": float(np.mean([r["t_local"] for r in rows])),
        "mean_t_exact": float(np.mean([r["t_exact"] for r in rows])),
        "by_n": {str(n): {"count": int(sum(r["n"] == n for r in rows)), "optimal_rate": float(np.mean([h for h, r in zip(hit, rows) if r["n"] == n]))} for n in (6, 7, 8, 9)},
        "seconds": time.time() - t0,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
