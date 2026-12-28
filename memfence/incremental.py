from typing import List, Optional, Tuple

import numpy as np

from .margin import INF, cluster_scores, pattern_margin
from .objective import FenceProblem


def _may_change(cs_old: np.ndarray, labels_old: np.ndarray, pattern, k: int, new_score: float, budgets, new_rid: int) -> bool:
    if new_rid in pattern.present or new_rid in pattern.absent:
        return True
    if k >= len(cs_old):
        return True
    req = {int(labels_old[i]) for i in pattern.present}
    forb = {int(labels_old[i]) for i in pattern.absent}
    if k in req or k in forb:
        return True
    if req & forb:
        return False
    free = np.sort(np.array([cs_old[c] for c in range(len(cs_old)) if c not in req and c not in forb], dtype=float))[::-1]
    r = len(req)
    for b in budgets:
        j = int(b) - r
        if j < 0 or j > len(free):
            continue
        threshold = free[j] if j < len(free) else -INF
        if new_score > threshold:
            return True
    return False


def insert_record(problem: FenceProblem, labels: np.ndarray, new_rid: int, base_margins: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
    cfg = problem.cfg
    old = np.asarray(labels, dtype=int).copy()
    mask = np.ones(problem.n, dtype=bool)
    mask[new_rid] = False
    k_old = int(old[mask].max()) + 1
    counts = np.bincount(old[mask], minlength=k_old)
    candidates = [k for k in range(k_old) if counts[k] < cfg.capacity] + [k_old]
    if base_margins is None:
        tmp = old.copy()
        tmp[new_rid] = k_old
        base_margins = problem.margins(tmp)
    best, best_val, recomputed = None, -np.inf, []
    for k in candidates:
        lab = old.copy()
        lab[new_rid] = k
        k_new = int(lab.max()) + 1
        rho = base_margins.copy()
        touched = 0
        for qi, pats in enumerate(problem.patterns):
            if not pats:
                continue
            sub = old.copy()
            sub[new_rid] = k_old
            cs_old = cluster_scores(np.where(mask, problem.scores[qi], -np.inf), sub, num_clusters=k_old + 1, pooling=cfg.pooling)[:k_old]
            new_score = float(problem.scores[qi][new_rid])
            if any(_may_change(cs_old, sub, p, k, new_score, cfg.budgets, new_rid) for p in pats):
                cs = cluster_scores(problem.scores[qi], lab, num_clusters=k_new, pooling=cfg.pooling)
                rho[qi] = min(pattern_margin(cs, lab, p, cfg.budgets) for p in pats)
                touched += 1
        vals = np.where(np.isinf(rho), 1.0, np.minimum(1.0, rho / cfg.tau))
        sim = 0.0
        if problem.sim is not None and k < k_old:
            members = np.where((old == k) & mask)[0]
            sim = float(problem.sim[new_rid, members].mean()) if len(members) else 0.0
        val = float(vals.mean()) + cfg.cohesion_weight * sim
        recomputed.append(touched)
        if val > best_val + 1e-12:
            best, best_val = lab, val
    return best, {"objective": best_val, "candidates": len(candidates), "recomputed_mean": float(np.mean(recomputed)) if recomputed else 0.0}
