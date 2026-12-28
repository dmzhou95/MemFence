import math
from typing import List, Optional, Sequence

import numpy as np

from .margin import compact
from .types import Probe


def flat_labels(n: int) -> np.ndarray:
    return np.arange(n)


def kmeans_labels(x: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    k = max(1, min(k, len(x)))
    return compact(KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x))


def split_oversized(x: np.ndarray, labels: np.ndarray, capacity: int, seed: int = 0) -> np.ndarray:
    labels = compact(labels).copy()
    nxt = int(labels.max()) + 1
    changed = True
    while changed:
        changed = False
        for k in np.unique(labels):
            idx = np.where(labels == k)[0]
            if len(idx) > capacity:
                sub = balanced_kmeans_labels(x[idx], capacity, seed)
                for s in np.unique(sub)[1:]:
                    labels[idx[sub == s]] = nxt
                    nxt += 1
                changed = True
    return compact(labels)


def balanced_kmeans_labels(x: np.ndarray, capacity: int, seed: int = 0) -> np.ndarray:
    n = len(x)
    k = max(1, math.ceil(n / capacity))
    if k == 1:
        return np.zeros(n, dtype=int)
    from sklearn.cluster import KMeans

    centers = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x).cluster_centers_
    dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    order = np.dstack(np.unravel_index(np.argsort(dist, axis=None), dist.shape))[0]
    labels = -np.ones(n, dtype=int)
    load = np.zeros(k, dtype=int)
    for i, c in order:
        if labels[i] >= 0 or load[c] >= capacity:
            continue
        labels[i] = c
        load[c] += 1
    return compact(labels)


def hdbscan_labels(x: np.ndarray, capacity: int, min_cluster_size: int = 3, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    raw = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(x)
    labels = raw.copy()
    nxt = int(raw.max()) + 1
    for i in np.where(raw < 0)[0]:
        labels[i] = nxt
        nxt += 1
    return split_oversized(x, labels, capacity, seed)


def temporal_labels(times: Sequence[float], sessions: Sequence[int], capacity: int) -> np.ndarray:
    order = np.lexsort((np.asarray(times), np.asarray(sessions)))
    labels = np.empty(len(order), dtype=int)
    cur, fill, last_session = 0, 0, None
    for i in order:
        if last_session is not None and (sessions[i] != last_session or fill >= capacity):
            cur += 1
            fill = 0
        labels[i] = cur
        fill += 1
        last_session = sessions[i]
    return compact(labels)


def _agglomerate(weights: np.ndarray, capacity: int, tie: Optional[np.ndarray] = None) -> np.ndarray:
    n = weights.shape[0]
    parent = list(range(n))
    members = {i: [i] for i in range(n)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    w = weights + (1e-6 * tie if tie is not None else 0.0)
    iu = np.triu_indices(n, 1)
    order = np.argsort(-w[iu], kind="stable")
    for idx in order:
        i, j = iu[0][idx], iu[1][idx]
        if w[i, j] <= 0:
            break
        a, b = find(i), find(j)
        if a == b or len(members[a]) + len(members[b]) > capacity:
            continue
        if weights[np.ix_(members[a], members[b])].min() < 0:
            continue
        parent[b] = a
        members[a] += members.pop(b)
    return compact(np.array([find(i) for i in range(n)]))


def coretrieval_labels(probe_scores: np.ndarray, capacity: int, topk: int = 32, x: Optional[np.ndarray] = None) -> np.ndarray:
    n = probe_scores.shape[1]
    w = np.zeros((n, n))
    for row in probe_scores:
        top = np.argsort(-row, kind="stable")[:topk]
        w[np.ix_(top, top)] += 1.0
    np.fill_diagonal(w, 0.0)
    tie = x @ x.T if x is not None else None
    labels = _agglomerate(w, capacity, tie)
    return labels


def pairstat_labels(probes: Sequence[Probe], n: int, capacity: int, x: Optional[np.ndarray] = None, pp_penalty: float = 1.0) -> np.ndarray:
    w = np.zeros((n, n))
    for p in probes:
        for pat in p.patterns:
            pres = sorted(pat.present)
            for a in pres:
                for b in pat.absent:
                    w[a, b] += 1.0
                    w[b, a] += 1.0
            for i, a in enumerate(pres):
                for b in pres[i + 1:]:
                    w[a, b] -= pp_penalty
                    w[b, a] -= pp_penalty
        sup = sorted(p.support)
        for i, a in enumerate(sup):
            for b in sup[i + 1:]:
                w[a, b] += 0.5
                w[b, a] += 0.5
    tie = x @ x.T if x is not None else None
    labels = _agglomerate(w, capacity, tie)
    if x is not None:
        rest = np.bincount(labels)
        singles = [i for i in range(n) if rest[labels[i]] == 1]
        if singles:
            sub = balanced_kmeans_labels(x[singles], capacity)
            base = int(labels.max()) + 1
            for i, s in zip(singles, sub):
                labels[i] = base + int(s)
    return compact(labels)


def clag_labels(texts: Sequence[str], x: np.ndarray, capacity: int, threshold: float = 0.55, router=None) -> np.ndarray:
    labels = -np.ones(len(texts), dtype=int)
    centroids: List[np.ndarray] = []
    members: List[List[int]] = []
    for i, t in enumerate(texts):
        choice = None
        if router is not None and centroids:
            choice = router(t, members)
        elif centroids:
            sims = np.array([c @ x[i] / max(np.linalg.norm(c), 1e-12) for c in centroids])
            best = int(np.argmax(sims))
            if sims[best] >= threshold:
                choice = best
        if choice is None:
            centroids.append(x[i].copy())
            members.append([i])
            labels[i] = len(members) - 1
        else:
            members[choice].append(i)
            centroids[choice] = x[members[choice]].mean(0)
            labels[i] = choice
    return split_oversized(x, labels, capacity)
