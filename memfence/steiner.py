import itertools
from collections import Counter
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from .exact import matching_labels, perfect_matchings
from .margin import INF, exposure_margin
from .types import Pattern

Triple = FrozenSet[int]


def cyclic_sts7(base: Tuple[int, int, int] = (0, 1, 3)) -> List[Triple]:
    return sorted({frozenset(((x + d) % 7) for d in base) for x in range(7)}, key=sorted)


def affine_sts9() -> List[Triple]:
    pts = [(a, b) for a in range(3) for b in range(3)]
    idx = {p: i for i, p in enumerate(pts)}
    lines = set()
    for p, q in itertools.combinations(pts, 2):
        r = ((-p[0] - q[0]) % 3, (-p[1] - q[1]) % 3)
        lines.add(frozenset((idx[p], idx[q], idx[r])))
    return sorted(lines, key=sorted)


def is_sts(triples: Sequence[Triple], v: int) -> bool:
    cover = Counter()
    for t in triples:
        if len(t) != 3:
            return False
        for pair in itertools.combinations(sorted(t), 2):
            cover[pair] += 1
    return len(cover) == v * (v - 1) // 2 and all(c == 1 for c in cover.values())


def relabel(triples: Sequence[Triple], perm: Sequence[int]) -> List[Triple]:
    return sorted({frozenset(perm[x] for x in t) for t in triples}, key=sorted)


def disjoint_partner(triples: Sequence[Triple], v: int, seed: int = 0, max_tries: int = 200000) -> Optional[List[Triple]]:
    base = set(triples)
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        perm = rng.permutation(v).tolist()
        other = relabel(triples, perm)
        if not (set(other) & base):
            return other
    return None


def failure_patterns(triples: Sequence[Triple], anchor: int, offset: int = 1) -> List[Pattern]:
    return [Pattern(frozenset(x + offset for x in t), frozenset({anchor})) for t in triples]


def role_statistics(patterns: Sequence[Pattern]) -> Tuple[Counter, Counter, Counter, Counter]:
    single_p, single_n, pair_pp, pair_pn = Counter(), Counter(), Counter(), Counter()
    for pat in patterns:
        for a in pat.present:
            single_p[a] += 1
        for a in pat.absent:
            single_n[a] += 1
        for a, b in itertools.combinations(sorted(pat.present), 2):
            pair_pp[(a, b)] += 1
        for a in pat.present:
            for b in pat.absent:
                pair_pn[(a, b)] += 1
    return single_p, single_n, pair_pp, pair_pn


def separation_table(v: int, scores: np.ndarray, budgets: Sequence[int] = (2,), seed: int = 0) -> Dict[str, object]:
    if v == 7:
        sts_a = cyclic_sts7()
    elif v == 9:
        sts_a = affine_sts9()
    else:
        raise ValueError("v must be 7 or 9")
    sts_b = disjoint_partner(sts_a, v, seed=seed)
    if sts_b is None:
        raise RuntimeError("no disjoint partner found")
    anchor = 0
    pats_a = failure_patterns(sts_a, anchor)
    pats_b = failure_patterns(sts_b, anchor)
    stats_equal = role_statistics(pats_a) == role_statistics(pats_b)
    n = v + 1
    rows = []
    for m in perfect_matchings(list(range(n))):
        lab = matching_labels(n, m)
        ra = exposure_margin(scores, lab, pats_a, budgets)
        rb = exposure_margin(scores, lab, pats_b, budgets)
        rows.append((tuple(sorted(tuple(sorted(p)) for p in m)), ra, rb))
    return {
        "v": v,
        "sts_a": [sorted(t) for t in sts_a],
        "sts_b": [sorted(t) for t in sts_b],
        "is_sts_a": is_sts(sts_a, v),
        "is_sts_b": is_sts(sts_b, v),
        "disjoint": not (set(sts_a) & set(sts_b)),
        "role_statistics_equal": stats_equal,
        "rows": rows,
    }


def summarize_separation(table: Dict[str, object], thresholds: Sequence[float]) -> Dict[str, object]:
    rows = table["rows"]
    out = {"num_partitions": len(rows), "thresholds": {}}
    for tau in thresholds:
        sa = {r[0] for r in rows if r[1] >= tau}
        sb = {r[0] for r in rows if r[2] >= tau}
        out["thresholds"][str(tau)] = {"task_a": len(sa), "task_b": len(sb), "both": len(sa & sb)}
    finite = sorted({round(r[1], 6) for r in rows if r[1] < INF} | {round(r[2], 6) for r in rows if r[2] < INF})
    out["finite_levels"] = finite
    hist_a = Counter("inf" if r[1] == INF else f"{r[1]:.3f}" for r in rows)
    hist_b = Counter("inf" if r[2] == INF else f"{r[2]:.3f}" for r in rows)
    out["hist_a"] = dict(sorted(hist_a.items()))
    out["hist_b"] = dict(sorted(hist_b.items()))
    return out
