import time
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from . import baselines as B
from .embed import TfidfEncoder, record_scores
from .margin import INF, compact, exposure_margin
from .objective import FenceConfig, FenceProblem
from .optimize import accopt_partition, memfence_partition
from .patterns import MiningConfig, attach_patterns
from .retrieval import pair_repair, read_context, recency_scores, without_stale
from .types import Episode

READ_MODES = ["none", "delete_stale", "recency", "pair_repair"]
METHODS = ["flat", "kmeans", "balanced_kmeans", "hdbscan", "temporal", "clag", "coretrieval", "pairstat", "accopt", "memfence"]
NEEDS_PATTERNS = {"pairstat", "accopt", "memfence"}


def build_partition(method: str, ep: Episode, x: np.ndarray, probe_scores: np.ndarray, cfg: FenceConfig, seed: int = 0, router=None) -> (Optional[np.ndarray], Dict):
    n = len(ep.records)
    t0 = time.time()
    info: Dict = {}
    if method == "flat":
        labels = None
    elif method == "kmeans":
        labels = B.kmeans_labels(x, max(1, int(np.ceil(n / cfg.capacity))), seed)
    elif method == "balanced_kmeans":
        labels = B.balanced_kmeans_labels(x, cfg.capacity, seed)
    elif method == "hdbscan":
        labels = B.hdbscan_labels(x, cfg.capacity, seed=seed)
    elif method == "temporal":
        labels = B.temporal_labels(ep.times(), [r.session for r in ep.records], cfg.capacity)
    elif method == "clag":
        labels = B.clag_labels(ep.texts(), x, cfg.capacity, router=router)
    elif method == "coretrieval":
        labels = B.coretrieval_labels(probe_scores, cfg.capacity, topk=cfg.nominal_budget * cfg.capacity, x=x)
    elif method == "pairstat":
        labels = B.pairstat_labels(ep.probes, n, cfg.capacity, x=x)
    elif method in ("accopt", "memfence"):
        init = B.balanced_kmeans_labels(x, cfg.capacity, seed)
        problem = FenceProblem(probe_scores, ep.probes, replace(cfg, seed=seed), embeddings=x)
        if method == "accopt":
            labels, info = accopt_partition(problem, init, seed)
        else:
            labels, info = memfence_partition(problem, init, seed)
    else:
        raise ValueError(method)
    info["build_seconds"] = time.time() - t0
    if labels is not None:
        info["num_clusters"] = int(compact(labels).max()) + 1
    return labels, info


def evaluate_episode(ep: Episode, method: str, encoder, reader, judge, cfg: FenceConfig, mining: Optional[MiningConfig] = None, seed: int = 0, noise: float = 0.0, budget: Optional[int] = None, router=None, read_mode: str = "none") -> List[Dict]:
    texts = ep.texts()
    if isinstance(encoder, TfidfEncoder) and not encoder.fitted:
        encoder.fit(texts + [p.text for p in ep.probes] + [q.text for q in ep.questions])
    x = encoder.encode(texts)
    probe_scores = record_scores(encoder, texts, [p.text for p in ep.probes]) if ep.probes else np.zeros((0, len(texts)))
    if method in NEEDS_PATTERNS and mining is not None and ep.probes and not any(p.patterns for p in ep.probes):
        attach_patterns(ep.probes, probe_scores, ep.records, reader, judge, mining)
    labels, info = build_partition(method, ep, x, probe_scores, cfg, seed, router)
    q_scores = record_scores(encoder, texts, [q.text for q in ep.questions])
    rng = np.random.default_rng(seed + 7)
    b = cfg.nominal_budget if budget is None else budget
    rows = []
    for qi, q in enumerate(ep.questions):
        s = q_scores[qi] + (rng.normal(0.0, noise, size=q_scores.shape[1]) if noise > 0 else 0.0)
        if read_mode == "delete_stale":
            s = without_stale(s, ep.records)
        elif read_mode == "recency":
            s = recency_scores(s, ep.times())
        ctx = read_context(method, s, labels, b, cfg.capacity, cfg.pooling)
        if read_mode == "delete_stale":
            ctx = [i for i in ctx if np.isfinite(s[i])]
        elif read_mode == "pair_repair":
            ctx = pair_repair(ctx, ep.records, s, b * cfg.capacity)
        pred = reader.answer(q.text, ep.records, ctx)
        ok = judge.correct(q.text, q.answer, pred)
        ctx_set = set(ctx)
        rows.append({
            "eid": ep.eid,
            "qid": q.qid,
            "method": method if read_mode == "none" else f"{method}+{read_mode}",
            "kind": q.kind,
            "category": q.category,
            "pred": pred,
            "gold": q.answer,
            "correct": bool(ok),
            "support_recalled": bool(set(q.support) <= ctx_set) if q.support else False,
            "stale": bool(q.stale),
            "stale_in_context": bool(set(q.stale) & ctx_set),
            "records_read": len(ctx),
            "build_seconds": info.get("build_seconds", 0.0),
            "num_clusters": info.get("num_clusters", len(texts)),
        })
    return rows


def probe_margins(ep: Episode, labels: np.ndarray, probe_scores: np.ndarray, cfg: FenceConfig) -> List[float]:
    out = []
    for qi, p in enumerate(ep.probes):
        out.append(exposure_margin(probe_scores[qi], labels, p.patterns, cfg.budgets, cfg.pooling) if p.patterns else INF)
    return out
