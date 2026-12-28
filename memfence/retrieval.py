from typing import List, Optional

import numpy as np

from .margin import cluster_scores


def top_clusters(cs: np.ndarray, budget: int) -> List[int]:
    return np.argsort(-cs, kind="stable")[:budget].tolist()


def read_partition(record_scores: np.ndarray, labels: np.ndarray, budget: Optional[int], pooling: str = "max", record_limit: Optional[int] = None) -> List[int]:
    labels = np.asarray(labels, dtype=int)
    cs = cluster_scores(record_scores, labels, pooling=pooling)
    order = top_clusters(cs, len(cs) if budget is None else budget)
    out: List[int] = []
    for k in order:
        members = np.where(labels == k)[0]
        if record_limit is not None and out and len(out) + len(members) > record_limit:
            break
        members = members[np.argsort(-record_scores[members], kind="stable")]
        out.extend(int(m) for m in members[: record_limit] if record_limit is None or len(out) < record_limit)
    return out


def read_flat(record_scores: np.ndarray, k: int) -> List[int]:
    return np.argsort(-record_scores, kind="stable")[:k].tolist()


def read_context(method: str, record_scores: np.ndarray, labels: Optional[np.ndarray], budget: int, capacity: int, pooling: str = "max") -> List[int]:
    if method == "flat" or labels is None:
        return read_flat(record_scores, budget * capacity)
    return read_partition(record_scores, labels, None, pooling, record_limit=budget * capacity)


def recency_scores(record_scores: np.ndarray, times, weight: float = 0.05) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    z = (t - t.mean()) / (t.std() + 1e-12)
    return record_scores + weight * z


def without_stale(record_scores: np.ndarray, records) -> np.ndarray:
    out = record_scores.copy()
    for r in records:
        if r.stale:
            out[r.rid] = -np.inf
    return out


def pair_repair(ctx: List[int], records, record_scores: np.ndarray, record_budget: int, max_extra: int = 4) -> List[int]:
    ctx = list(ctx)
    present = set(ctx)
    linked = set()
    for rid in list(ctx):
        r = records[rid]
        if not (r.stale and r.slot):
            continue
        for o in records:
            if o.slot != r.slot:
                continue
            linked.add(o.rid)
            if not o.stale and o.rid not in present:
                ctx.append(o.rid)
                present.add(o.rid)
    overflow = len(ctx) - record_budget - max_extra
    if overflow > 0:
        removable = sorted((i for i in ctx if i not in linked), key=lambda i: record_scores[i])
        drop = set(removable[:overflow])
        ctx = [i for i in ctx if i not in drop]
    return ctx
