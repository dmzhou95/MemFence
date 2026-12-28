import itertools
import math
from typing import Iterable, Sequence

import numpy as np

from .types import Pattern

INF = math.inf


def compact(labels: Sequence[int]) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    order = {}
    out = np.empty_like(labels)
    for idx, lab in enumerate(labels):
        if lab not in order:
            order[lab] = len(order)
        out[idx] = order[lab]
    return out


def cluster_scores(record_scores: np.ndarray, labels: np.ndarray, num_clusters: int = None, pooling: str = "max") -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    k = int(labels.max()) + 1 if num_clusters is None else int(num_clusters)
    if pooling == "max":
        out = np.full(k, -np.inf)
        np.maximum.at(out, labels, record_scores)
        return out
    if pooling == "mean":
        sums = np.zeros(k)
        cnt = np.zeros(k)
        np.add.at(sums, labels, record_scores)
        np.add.at(cnt, labels, 1.0)
        return np.where(cnt > 0, sums / np.maximum(cnt, 1.0), -np.inf)
    raise ValueError(f"unknown pooling {pooling}")


def _roles(labels: np.ndarray, pattern: Pattern):
    req = {int(labels[i]) for i in pattern.present}
    forb = {int(labels[i]) for i in pattern.absent}
    return req, forb


def pattern_margin(cs: np.ndarray, labels: np.ndarray, pattern: Pattern, budgets: Iterable[int]) -> float:
    req, forb = _roles(labels, pattern)
    if req & forb:
        return INF
    r = len(req)
    min_req = min(cs[k] for k in req) if req else INF
    max_forb = max(cs[k] for k in forb) if forb else -INF
    free = np.sort(np.array([cs[k] for k in range(len(cs)) if k not in req and k not in forb], dtype=float))[::-1]
    best = INF
    for b in budgets:
        j = int(b) - r
        if j < 0 or j > len(free):
            continue
        low_in = min(min_req, free[j - 1]) if j > 0 else min_req
        high_out = max(max_forb, free[j]) if j < len(free) else max_forb
        if low_in == INF or high_out == -INF:
            gap = 0.0
        else:
            gap = 0.5 * max(0.0, high_out - low_in)
        best = min(best, gap)
    return best


def pattern_margin_lp(cs: np.ndarray, labels: np.ndarray, pattern: Pattern, budgets: Iterable[int]) -> float:
    from scipy.optimize import linprog

    req, forb = _roles(labels, pattern)
    if req & forb:
        return INF
    k_total = len(cs)
    free = [k for k in range(k_total) if k not in req and k not in forb]
    best = INF
    nv = k_total + 1
    box_rows = []
    for k in range(k_total):
        row = np.zeros(nv)
        row[k] = 1.0
        row[k_total] = -1.0
        box_rows.append(row)
        row = np.zeros(nv)
        row[k] = -1.0
        row[k_total] = -1.0
        box_rows.append(row)
    for b in budgets:
        j = int(b) - len(req)
        if j < 0 or j > len(free):
            continue
        for extra in itertools.combinations(free, j):
            chosen = set(req) | set(extra)
            rows = list(box_rows)
            rhs = [0.0] * len(box_rows)
            for i in chosen:
                for o in range(k_total):
                    if o in chosen:
                        continue
                    row = np.zeros(nv)
                    row[i] = -1.0
                    row[o] = 1.0
                    rows.append(row)
                    rhs.append(float(cs[i] - cs[o]))
            c = np.zeros(nv)
            c[k_total] = 1.0
            bounds = [(None, None)] * k_total + [(0.0, None)]
            res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
            if res.status == 0:
                best = min(best, float(res.fun))
    return best


def exposure_margin(record_scores: np.ndarray, labels: np.ndarray, patterns: Sequence[Pattern], budgets: Iterable[int], pooling: str = "max") -> float:
    if not patterns:
        return INF
    labels = np.asarray(labels, dtype=int)
    cs = cluster_scores(record_scores, labels, pooling=pooling)
    budgets = tuple(budgets)
    return min(pattern_margin(cs, labels, p, budgets) for p in patterns)


def reached_at_nominal(record_scores: np.ndarray, labels: np.ndarray, pattern: Pattern, budget: int, pooling: str = "max") -> bool:
    labels = np.asarray(labels, dtype=int)
    cs = cluster_scores(record_scores, labels, pooling=pooling)
    top = set(np.argsort(-cs, kind="stable")[:budget].tolist())
    req, forb = _roles(labels, pattern)
    return req <= top and not (forb & top)
