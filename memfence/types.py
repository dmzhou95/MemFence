from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional, Tuple


@dataclass(frozen=True)
class Record:
    rid: int
    text: str
    time: float = 0.0
    session: int = 0
    slot: Optional[str] = None
    value: Optional[str] = None
    stale: bool = False


@dataclass(frozen=True)
class Pattern:
    present: FrozenSet[int]
    absent: FrozenSet[int] = frozenset()

    def size(self) -> Tuple[int, int]:
        return len(self.present), len(self.absent)

    def records(self) -> FrozenSet[int]:
        return self.present | self.absent


@dataclass
class Probe:
    qid: str
    text: str
    answer: str
    support: FrozenSet[int]
    patterns: List[Pattern] = field(default_factory=list)
    kind: str = "current"


@dataclass
class Question:
    qid: str
    text: str
    answer: str
    support: FrozenSet[int]
    stale: FrozenSet[int] = frozenset()
    kind: str = "current"
    category: str = ""


@dataclass
class Episode:
    eid: str
    records: List[Record]
    probes: List[Probe] = field(default_factory=list)
    questions: List[Question] = field(default_factory=list)

    def texts(self) -> List[str]:
        return [r.text for r in self.records]

    def times(self) -> List[float]:
        return [r.time for r in self.records]
