import json
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from .types import Episode, Probe, Question, Record

LOCOMO_CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def load_longmemeval(path: str, limit: Optional[int] = None) -> List[Episode]:
    with open(path) as f:
        rows = json.load(f)
    episodes = []
    for row in rows[:limit]:
        records: List[Record] = []
        support = set()
        for s_idx, (session, date) in enumerate(zip(row["haystack_sessions"], row["haystack_dates"])):
            turn = 0
            while turn < len(session):
                user = session[turn]
                text = f"{user['role']}: {user['content']}"
                hit = bool(user.get("has_answer", False))
                if turn + 1 < len(session) and session[turn + 1]["role"] != user["role"]:
                    nxt = session[turn + 1]
                    text += f"\n{nxt['role']}: {nxt['content']}"
                    hit = hit or bool(nxt.get("has_answer", False))
                    turn += 2
                else:
                    turn += 1
                rid = len(records)
                records.append(Record(rid=rid, text=f"({date}) {text}", time=float(rid), session=s_idx))
                if hit:
                    support.add(rid)
        kind = "current" if row["question_type"] == "knowledge-update" else "other"
        q = Question(qid=row["question_id"], text=row["question"], answer=str(row["answer"]), support=frozenset(support), kind=kind, category=row["question_type"])
        episodes.append(Episode(eid=row["question_id"], records=records, questions=[q]))
    return episodes


def load_locomo(path: str, categories: Sequence[int] = (1, 2, 3, 4)) -> List[Episode]:
    with open(path) as f:
        rows = json.load(f)
    episodes = []
    for e_idx, sample in enumerate(rows):
        conv = sample["conversation"]
        records: List[Record] = []
        dia_to_rid: Dict[str, int] = {}
        keys = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
        for k in keys:
            s_idx = int(k.split("_")[1])
            date = conv.get(f"{k}_date_time", "")
            for turn in conv[k]:
                rid = len(records)
                records.append(Record(rid=rid, text=f"({date}) {turn['speaker']}: {turn['text']}", time=float(rid), session=s_idx))
                dia_to_rid[turn["dia_id"]] = rid
        questions = []
        for q_idx, qa in enumerate(sample["qa"]):
            if qa.get("category") not in categories or "answer" not in qa:
                continue
            sup = frozenset(dia_to_rid[d] for d in qa.get("evidence", []) if d in dia_to_rid)
            kind = "current" if qa["category"] == 2 else "other"
            questions.append(Question(qid=f"locomo{e_idx}-{q_idx}", text=qa["question"], answer=str(qa["answer"]), support=sup, kind=kind, category=LOCOMO_CATEGORIES[qa["category"]]))
        episodes.append(Episode(eid=f"locomo{e_idx}", records=records, questions=questions))
    return episodes


def load_factconsolidation(path: str, context_key: str = "context", questions_key: str = "questions", answers_key: str = "answers", split_name: str = "fc") -> List[Episode]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    episodes = []
    for e_idx, row in enumerate(rows):
        facts = [ln.strip() for ln in row[context_key].split("\n") if ln.strip()]
        records = []
        for i, fact in enumerate(facts):
            m = re.match(r"^(\d+)[.:)]\s*(.*)$", fact)
            serial = float(m.group(1)) if m else float(i)
            records.append(Record(rid=i, text=fact, time=serial, session=0))
        questions = []
        for q_idx, (q, a) in enumerate(zip(row[questions_key], row[answers_key])):
            ans = a[0] if isinstance(a, list) else a
            questions.append(Question(qid=f"{split_name}{e_idx}-{q_idx}", text=q, answer=str(ans), support=frozenset(), kind="current", category=split_name))
        episodes.append(Episode(eid=f"{split_name}{e_idx}", records=records, questions=questions))
    return episodes


class StateAnnotator:
    def __init__(self, client):
        self.client = client

    def facts(self, record: Record) -> List[dict]:
        from .prompts import EXTRACT_SYSTEM, EXTRACT_TEMPLATE

        out = self.client.chat([{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": EXTRACT_TEMPLATE.format(time=record.time, text=record.text)}])
        facts = []
        for line in out.splitlines():
            line = line.strip().rstrip(",")
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if {"entity", "attribute", "value", "operation"} <= set(obj):
                facts.append(obj)
        return facts

    def annotate(self, ep: Episode) -> Episode:
        chains: Dict[str, List[tuple]] = defaultdict(list)
        for r in ep.records:
            for fct in self.facts(r):
                slot = f"{str(fct['entity']).lower().strip()}|{str(fct['attribute']).lower().strip()}"
                val = None if fct["operation"] == "cancel" else str(fct["value"])
                chains[slot].append((r.time, r.rid, val))
        slot_of: Dict[int, tuple] = {}
        for slot, items in chains.items():
            items.sort()
            values = [v for _, _, v in items if v is not None]
            if len(set(values)) < 2:
                continue
            latest = values[-1]
            for _, rid, val in items:
                stale = val is not None and val != latest
                slot_of[rid] = (slot, val, stale)
        records = []
        for r in ep.records:
            if r.rid in slot_of:
                slot, val, stale = slot_of[r.rid]
                records.append(Record(rid=r.rid, text=r.text, time=r.time, session=r.session, slot=slot, value=val, stale=stale))
            else:
                records.append(r)
        questions = []
        for q in ep.questions:
            slots = {records[i].slot for i in q.support if records[i].slot}
            stale = frozenset(r.rid for r in records if r.slot in slots and r.stale)
            questions.append(Question(qid=q.qid, text=q.text, answer=q.answer, support=q.support, stale=stale, kind=q.kind, category=q.category))
        return Episode(eid=ep.eid, records=records, probes=ep.probes, questions=questions)


def make_probes(ep: Episode, cutoff_time: Optional[float] = None) -> List[Probe]:
    from .prompts import PROBE_TEMPLATES_CURRENT, PROBE_TEMPLATES_HISTORY

    by_slot: Dict[str, List[Record]] = defaultdict(list)
    for r in ep.records:
        if r.slot and (cutoff_time is None or r.time <= cutoff_time):
            by_slot[r.slot].append(r)
    probes = []
    for slot, recs in sorted(by_slot.items()):
        recs.sort(key=lambda r: r.time)
        vals = [r for r in recs if r.value is not None]
        if len({r.value for r in vals}) < 2:
            continue
        entity, attribute = slot.split("|", 1)
        latest = vals[-1]
        first = vals[0]
        probes.append(Probe(qid=f"{ep.eid}-{slot}-cur", text=PROBE_TEMPLATES_CURRENT[0].format(attribute=attribute, entity=entity), answer=latest.value, support=frozenset({latest.rid}), kind="current"))
        probes.append(Probe(qid=f"{ep.eid}-{slot}-hist", text=PROBE_TEMPLATES_HISTORY[0].format(attribute=attribute, entity=entity), answer=first.value, support=frozenset({first.rid}), kind="history"))
    return probes
