import math
from typing import Dict, List, Sequence

import numpy as np


def accuracy(correct: Sequence[bool]) -> float:
    return 100.0 * float(np.mean(correct)) if len(correct) else float("nan")


def mpr_rate(rows: Sequence[Dict]) -> float:
    eligible = [r for r in rows if r["stale"] and r["support_recalled"]]
    if not eligible:
        return float("nan")
    bad = [r for r in eligible if (not r["correct"]) and r["stale_in_context"]]
    return 100.0 * len(bad) / len(eligible)


def evidence_recall(rows: Sequence[Dict]) -> float:
    return 100.0 * float(np.mean([r["support_recalled"] for r in rows])) if rows else float("nan")


def certified_fraction(rhos: Sequence[float], tau: float) -> float:
    rhos = np.asarray(rhos, dtype=float)
    return 100.0 * float(np.mean(rhos >= tau)) if len(rhos) else float("nan")


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_pvalue(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = d.mean()
    centered = d - obs
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = centered[idx].mean(1)
    return float((np.abs(boot) >= abs(obs)).mean())


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    po = float(np.mean(a == b))
    cats = np.union1d(a, b)
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def summarize(rows: List[Dict]) -> Dict[str, float]:
    cur = [r for r in rows if r["kind"] == "current"]
    hist = [r for r in rows if r["kind"] == "history"]
    return {
        "acc": accuracy([r["correct"] for r in rows]),
        "acc_current": accuracy([r["correct"] for r in cur]),
        "acc_history": accuracy([r["correct"] for r in hist]),
        "mpr": mpr_rate(rows),
        "evidence_recall": evidence_recall(rows),
        "records_read": float(np.mean([r["records_read"] for r in rows])) if rows else float("nan"),
        "n": len(rows),
    }
