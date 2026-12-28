from typing import Callable, Optional, Tuple

import numpy as np

from .margin import compact
from .objective import FenceProblem


def _targets(labels: np.ndarray, i: int, partners: set, emb: Optional[np.ndarray], full_limit: int, near: int) -> list:
    k_total = int(labels.max()) + 1
    own = int(labels[i])
    if k_total <= full_limit or emb is None:
        return [k for k in range(k_total) if k != own]
    out = {int(labels[j]) for j in partners}
    cent = np.zeros((k_total, emb.shape[1]))
    np.add.at(cent, labels, emb)
    sims = cent @ emb[i]
    for k in np.argsort(-sims)[: near + 1]:
        out.add(int(k))
    out.discard(own)
    return sorted(out)


def _moves(labels: np.ndarray, i: int, partners: set, capacity: int, allow_new: bool, emb, full_limit: int, near: int):
    counts = np.bincount(labels)
    for k in _targets(labels, i, partners, emb, full_limit, near):
        if counts[k] < capacity:
            new = labels.copy()
            new[i] = k
            yield new
    swap_pool = set(partners)
    for k in {int(labels[j]) for j in partners}:
        swap_pool |= set(np.where(labels == k)[0].tolist())
    for j in sorted(swap_pool):
        if labels[j] != labels[i]:
            new = labels.copy()
            new[i], new[j] = labels[j], labels[i]
            yield new
    if allow_new and counts[labels[i]] > 1:
        new = labels.copy()
        new[i] = int(labels.max()) + 1
        yield new


def local_search(problem: FenceProblem, init: np.ndarray, score_fn: Callable[[np.ndarray], float], rng: np.random.Generator, max_rounds: int, recall_ref: float, full_limit: int = 32, near: int = 4) -> Tuple[np.ndarray, float, int]:
    labels = compact(init)
    best = score_fn(labels)
    touched = problem.touched_records()
    partners = problem.partners()
    max_k = problem.cfg.max_new_clusters
    evaluations = 0
    for _ in range(max_rounds):
        improved = False
        for i in rng.permutation(touched):
            allow_new = max_k is None or int(labels.max()) + 1 < max_k
            for cand in _moves(labels, int(i), partners[int(i)], problem.cfg.capacity, allow_new, problem.emb, full_limit, near):
                cand = compact(cand)
                if not problem.feasible(cand, recall_ref):
                    continue
                evaluations += 1
                val = score_fn(cand)
                if val > best + 1e-12:
                    labels, best, improved = cand, val, True
                    break
        if not improved:
            break
    return labels, best, evaluations


def _kick(problem: FenceProblem, labels: np.ndarray, rng: np.random.Generator, strength: int, recall_ref: float) -> np.ndarray:
    out = labels.copy()
    touched = problem.touched_records()
    if not touched:
        return out
    for _ in range(strength * 8):
        i = int(rng.choice(touched))
        cand = out.copy()
        if rng.random() < 0.5:
            j = int(rng.integers(0, len(out)))
            cand[i], cand[j] = out[j], out[i]
        else:
            counts = np.bincount(out)
            room = [k for k in range(len(counts)) if counts[k] < problem.cfg.capacity and k != out[i]]
            cand[i] = int(rng.choice(room)) if room and rng.random() < 0.7 else int(out.max()) + 1
        cand = compact(cand)
        if problem.feasible(cand, recall_ref):
            out = cand
            strength -= 1
            if strength <= 0:
                break
    return out


def iterated_local_search(problem: FenceProblem, init: np.ndarray, score_fn: Callable[[np.ndarray], float], seed: int) -> Tuple[np.ndarray, float, int, float]:
    init = compact(init)
    recall_ref = problem.recall(init)
    rng = np.random.default_rng(seed)
    best_labels, best_val, total = local_search(problem, init, score_fn, rng, problem.cfg.max_rounds, recall_ref)
    for _ in range(problem.cfg.restarts):
        start = _kick(problem, best_labels, rng, strength=3, recall_ref=recall_ref)
        labels, val, ev = local_search(problem, start, score_fn, rng, problem.cfg.max_rounds, recall_ref)
        total += ev
        if val > best_val + 1e-12:
            best_labels, best_val = labels, val
    return best_labels, best_val, total, recall_ref


def memfence_partition(problem: FenceProblem, init: np.ndarray, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
    seed = problem.cfg.seed if seed is None else seed
    labels, _, total, recall_ref = iterated_local_search(problem, init, problem.value, seed)
    info = {
        "objective": float(problem.fence_value(labels)),
        "recall": float(problem.recall(labels)),
        "recall_ref": float(recall_ref),
        "evaluations": int(total),
        "num_clusters": int(labels.max()) + 1,
    }
    return labels, info


def accopt_partition(problem: FenceProblem, init: np.ndarray, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
    seed = problem.cfg.seed if seed is None else seed
    score = lambda lab: problem.nominal_success(lab) + problem.cfg.cohesion_weight * problem.cohesion(lab)
    labels, _, total, recall_ref = iterated_local_search(problem, init, score, seed)
    info = {
        "nominal_success": float(problem.nominal_success(labels)),
        "objective": float(problem.fence_value(labels)),
        "recall": float(problem.recall(labels)),
        "evaluations": int(total),
    }
    return labels, info
