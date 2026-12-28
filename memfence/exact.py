from typing import Iterator, List, Optional, Tuple

import numpy as np

from .objective import FenceProblem


def set_partitions(n: int, capacity: Optional[int] = None, max_blocks: Optional[int] = None) -> Iterator[List[int]]:
    labels = [0] * n
    sizes: List[int] = []
    cap = n if capacity is None else capacity

    def rec(i: int):
        if i == n:
            yield list(labels)
            return
        k = len(sizes)
        for b in range(k + 1):
            if b < k:
                if sizes[b] >= cap:
                    continue
                labels[i] = b
                sizes[b] += 1
                yield from rec(i + 1)
                sizes[b] -= 1
            else:
                if max_blocks is not None and k >= max_blocks:
                    continue
                labels[i] = b
                sizes.append(1)
                yield from rec(i + 1)
                sizes.pop()

    yield from rec(0)


def perfect_matchings(items: List[int]) -> Iterator[List[Tuple[int, int]]]:
    if not items:
        yield []
        return
    first = items[0]
    for idx in range(1, len(items)):
        pair = (first, items[idx])
        rest = items[1:idx] + items[idx + 1:]
        for m in perfect_matchings(rest):
            yield [pair] + m


def matching_labels(n: int, matching: List[Tuple[int, int]]) -> np.ndarray:
    labels = np.empty(n, dtype=int)
    for k, (a, b) in enumerate(matching):
        labels[a] = k
        labels[b] = k
    return labels


def exact_optimum(problem: FenceProblem, recall_ref: float, score: str = "fence") -> Tuple[np.ndarray, float, int]:
    best_labels, best_val, count = None, -np.inf, 0
    for lab in set_partitions(problem.n, problem.cfg.capacity):
        lab = np.asarray(lab, dtype=int)
        if not problem.feasible(lab, recall_ref):
            continue
        count += 1
        val = problem.fence_value(lab) if score == "fence" else problem.value(lab)
        if val > best_val + 1e-12:
            best_labels, best_val = lab, val
    return best_labels, float(best_val), count
