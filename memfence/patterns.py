from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set

import numpy as np

from .types import Pattern, Probe, Record


@dataclass
class MiningConfig:
    samples: int = 16
    sigma: float = 0.05
    context_size: int = 32
    max_calls: int = 400
    seed: int = 0


class FailureOracle:
    def __init__(self, reader, judge, records: Sequence[Record], probe: Probe, max_calls: int):
        self.reader = reader
        self.judge = judge
        self.records = records
        self.probe = probe
        self.cache: Dict[FrozenSet[int], bool] = {}
        self.calls = 0
        self.max_calls = max_calls

    def wrong(self, ids: Iterable[int]) -> bool:
        key = frozenset(ids)
        if key in self.cache:
            return self.cache[key]
        if self.calls >= self.max_calls:
            return False
        self.calls += 1
        pred = self.reader.answer(self.probe.text, self.records, sorted(key))
        res = not self.judge.correct(self.probe.text, self.probe.answer, pred)
        self.cache[key] = res
        return res


def ddmin(context: Sequence[int], wrong: Callable[[Iterable[int]], bool]) -> FrozenSet[int]:
    cur = list(context)
    n = 2
    while len(cur) >= 2:
        size = max(1, len(cur) // n)
        chunks = [cur[i:i + size] for i in range(0, len(cur), size)]
        reduced = False
        for ch in chunks:
            rest = [x for x in cur if x not in ch]
            if rest and wrong(rest):
                cur = rest
                n = max(n - 1, 2)
                reduced = True
                break
        if not reduced:
            if n >= len(cur):
                break
            n = min(len(cur), 2 * n)
    return frozenset(cur)


def rescuers(present: FrozenSet[int], candidates: Iterable[int], wrong: Callable[[Iterable[int]], bool]) -> FrozenSet[int]:
    out = set()
    for r in candidates:
        if r in present:
            continue
        if not wrong(set(present) | {r}):
            out.add(r)
    return frozenset(out)


def linked_records(records: Sequence[Record], probe: Probe) -> Set[int]:
    slots = {records[i].slot for i in probe.support if records[i].slot}
    return {r.rid for r in records if r.slot in slots}


def mine_probe(probe: Probe, scores: np.ndarray, records: Sequence[Record], reader, judge, cfg: MiningConfig, rng: np.random.Generator) -> List[Pattern]:
    oracle = FailureOracle(reader, judge, records, probe, cfg.max_calls)
    found: Set[Pattern] = set()
    candidates = sorted(set(probe.support) | linked_records(records, probe))
    for _ in range(cfg.samples):
        noisy = scores + rng.normal(0.0, cfg.sigma, size=scores.shape)
        ctx = np.argsort(-noisy, kind="stable")[: cfg.context_size].tolist()
        if not oracle.wrong(ctx):
            continue
        present = ddmin(ctx, oracle.wrong)
        absent = rescuers(present, candidates, oracle.wrong)
        found.add(Pattern(present, absent))
        if oracle.calls >= cfg.max_calls:
            break
    return sorted(found, key=lambda p: (len(p.present), sorted(p.present)))


def chain_candidates(records: Sequence[Record], probe: Probe) -> List[Pattern]:
    slots = {records[i].slot for i in probe.support if records[i].slot}
    out = []
    for slot in slots:
        chain = sorted((r for r in records if r.slot == slot), key=lambda r: r.time)
        stale = frozenset(r.rid for r in chain if r.stale)
        fixes = frozenset(r.rid for r in chain if not r.stale and r.value is None)
        if stale:
            out.append(Pattern(stale, fixes))
    return out


def verify_candidates(cands: Sequence[Pattern], probe: Probe, records: Sequence[Record], reader, judge, max_calls: int = 64) -> List[Pattern]:
    oracle = FailureOracle(reader, judge, records, probe, max_calls)
    kept = []
    for pat in cands:
        base = set(pat.present) | set(probe.support)
        base -= set(pat.absent)
        if not oracle.wrong(base):
            continue
        present = ddmin(sorted(base), oracle.wrong)
        absent = rescuers(present, sorted(pat.absent | linked_records(records, probe)), oracle.wrong)
        kept.append(Pattern(present, absent))
    return sorted(set(kept), key=lambda p: (len(p.present), sorted(p.present)))


def attach_patterns(probes: Sequence[Probe], probe_scores: np.ndarray, records: Sequence[Record], reader, judge, cfg: MiningConfig, use_chains: bool = True) -> int:
    rng = np.random.default_rng(cfg.seed)
    total = 0
    for qi, probe in enumerate(probes):
        pats = set(mine_probe(probe, probe_scores[qi], records, reader, judge, cfg, rng))
        if use_chains:
            pats |= set(verify_candidates(chain_candidates(records, probe), probe, records, reader, judge))
        probe.patterns = sorted(pats, key=lambda p: (len(p.present), sorted(p.present)))
        total += len(probe.patterns)
    return total
