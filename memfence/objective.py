import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .margin import INF, cluster_scores, compact, pattern_margin
from .types import Pattern, Probe


@dataclass
class FenceConfig:
    tau: float = 0.05
    budgets: Tuple[int, ...] = (3, 4, 5)
    nominal_budget: int = 4
    capacity: int = 8
    delta: float = 0.01
    pooling: str = "max"
    max_rounds: int = 30
    restarts: int = 3
    seed: int = 0
    use_absent: bool = True
    hard_only: bool = False
    utility_constraint: bool = True
    cohesion_weight: float = 1e-3
    max_new_clusters: Optional[int] = None


class FenceProblem:
    def __init__(self, probe_scores: np.ndarray, probes: Sequence[Probe], cfg: FenceConfig, embeddings: Optional[np.ndarray] = None):
        self.scores = np.asarray(probe_scores, dtype=float)
        self.probes = list(probes)
        self.cfg = cfg
        self.n = self.scores.shape[1]
        self.emb = embeddings
        self.sim = embeddings @ embeddings.T if embeddings is not None else None
        self.patterns: List[List[Pattern]] = []
        for p in self.probes:
            pats = []
            for pat in p.patterns:
                if not cfg.use_absent:
                    pat = Pattern(pat.present, frozenset())
                if pat.present:
                    pats.append(pat)
            self.patterns.append(pats)

    def margins(self, labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels, dtype=int)
        k = int(labels.max()) + 1
        out = np.full(len(self.probes), INF)
        for qi, pats in enumerate(self.patterns):
            if not pats:
                continue
            cs = cluster_scores(self.scores[qi], labels, num_clusters=k, pooling=self.cfg.pooling)
            out[qi] = min(pattern_margin(cs, labels, pat, self.cfg.budgets) for pat in pats)
        return out

    def fence_value(self, labels: np.ndarray) -> float:
        rho = self.margins(labels)
        if self.cfg.hard_only:
            vals = np.where(np.isinf(rho), 1.0, 0.0)
        else:
            vals = np.where(np.isinf(rho), 1.0, np.minimum(1.0, rho / self.cfg.tau))
        return float(vals.mean()) if len(vals) else 1.0

    def cohesion(self, labels: np.ndarray) -> float:
        if self.emb is None:
            return 0.0
        labels = np.asarray(labels, dtype=int)
        total = 0.0
        pairs = 0
        for k in np.unique(labels):
            idx = np.where(labels == k)[0]
            if len(idx) < 2:
                continue
            sim = self.sim[np.ix_(idx, idx)]
            m = len(idx)
            total += (sim.sum() - np.trace(sim)) / 2.0
            pairs += m * (m - 1) / 2.0
        return float(total / pairs) if pairs else 0.0

    def value(self, labels: np.ndarray) -> float:
        return self.fence_value(labels) + self.cfg.cohesion_weight * self.cohesion(labels)

    def recall(self, labels: np.ndarray) -> float:
        labels = np.asarray(labels, dtype=int)
        k = int(labels.max()) + 1
        hits = 0
        counted = 0
        for qi, p in enumerate(self.probes):
            if not p.support:
                continue
            counted += 1
            cs = cluster_scores(self.scores[qi], labels, num_clusters=k, pooling=self.cfg.pooling)
            top = set(np.argsort(-cs, kind="stable")[: self.cfg.nominal_budget].tolist())
            need = {int(labels[i]) for i in p.support}
            hits += int(need <= top)
        return hits / counted if counted else 1.0

    def nominal_success(self, labels: np.ndarray) -> float:
        labels = np.asarray(labels, dtype=int)
        k = int(labels.max()) + 1
        ok = 0
        for qi, p in enumerate(self.probes):
            cs = cluster_scores(self.scores[qi], labels, num_clusters=k, pooling=self.cfg.pooling)
            top = set(np.argsort(-cs, kind="stable")[: self.cfg.nominal_budget].tolist())
            need = {int(labels[i]) for i in p.support}
            good = need <= top
            for pat in self.patterns[qi]:
                req = {int(labels[i]) for i in pat.present}
                forb = {int(labels[i]) for i in pat.absent}
                if req <= top and not (forb & top):
                    good = False
                    break
            ok += int(good)
        return ok / len(self.probes) if self.probes else 1.0

    def capacity_ok(self, labels: np.ndarray) -> bool:
        counts = np.bincount(np.asarray(labels, dtype=int))
        return bool(counts.max() <= self.cfg.capacity)

    def feasible(self, labels: np.ndarray, recall_ref: float) -> bool:
        if not self.capacity_ok(labels):
            return False
        if self.cfg.utility_constraint and self.recall(labels) < recall_ref - self.cfg.delta - 1e-12:
            return False
        return True

    def touched_records(self) -> List[int]:
        s = set()
        for p, pats in zip(self.probes, self.patterns):
            s |= set(p.support)
            for pat in pats:
                s |= set(pat.present) | set(pat.absent)
        return sorted(s)

    def partners(self) -> List[set]:
        out = [set() for _ in range(self.n)]
        for p, pats in zip(self.probes, self.patterns):
            for pat in pats:
                group = set(pat.present) | set(pat.absent)
                for i in group:
                    out[i] |= group - {i}
            for i in p.support:
                out[i] |= set(p.support) - {i}
        return out
