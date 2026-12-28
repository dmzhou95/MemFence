import json
from dataclasses import asdict
from typing import Dict, List

import numpy as np

from .types import Episode, Probe, Question, Record

EVENTS = ["reading group", "team standup", "book club", "yoga class", "project review", "piano lesson", "chess meetup", "family dinner", "hackathon kickoff", "grant meeting", "pottery workshop", "volunteer shift", "lab sync", "mentoring session", "board game night", "language exchange", "photo walk", "budget review", "choir rehearsal", "dentist visit", "career fair", "poetry circle", "robotics club", "running club"]
VENUES = ["West Hall", "East Hall", "Room 204", "the library annex", "Cafe Lumen", "the rooftop terrace", "Studio B", "the community center", "Conference Room Atlas", "the north lounge", "Hangar 3", "the garden pavilion", "Room 118", "the media lab", "Harbor Room", "the old gym"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TIMES = ["9 am", "10 am", "11 am", "1 pm", "2 pm", "3 pm", "4 pm", "5 pm", "6 pm", "7 pm"]
NAMES = ["Maya", "Omar", "Lena", "Kofi", "Ines", "Ravi", "Sofia", "Tomas", "Aiko", "Daniel", "Priya", "Hugo"]
FOODS = ["ramen", "shakshuka", "lentil soup", "banana bread", "pad thai", "risotto", "tacos", "dumplings"]
BOOKS = ["a novel about lighthouses", "a history of maps", "a cookbook from Lisbon", "a memoir about chess", "a guide to bird songs"]
PLACES = ["the farmers market", "the botanical garden", "the river trail", "the science museum", "the night market"]

ORIGINAL = ["The {e} on {d} will be held at {v}.", "I booked {v} for the {e} on {d}.", "Plan for {d}: the {e} takes place at {v}."]
REMINDER = ["Reminder: the {e} is at {v} this {d}.", "Don't forget, {v} for the {e} on {d}.", "Heads-up for everyone: the {e} meets in {v} on {d}.", "Quick note to self: bring snacks to {v} for the {e}."]
CORRECTION = ["Update: the {e} has moved to {w}.", "Change of plans, the {e} is now at {w}.", "The {e} was relocated to {w} for {d}."]
RETRACTION = ["The original {v} booking for the {e} is officially cancelled.", "Please ignore earlier messages about {v} for the {e}; that booking no longer exists.", "{v} is no longer reserved for the {e}."]
STABLE = ["The {e} always starts at {t}.", "As usual, the {e} begins at {t}."]
DISTRACT = ["I tried a new {f} recipe yesterday and it turned out great.", "{n} recommended {b} to me.", "Spent the afternoon at {p} with {n}.", "{n} asked whether I could help with a spreadsheet.", "Need to buy groceries: {f} ingredients and coffee.", "Watched a documentary about deep sea creatures.", "{n} is visiting {p} next month.", "My phone battery has been draining fast lately."]

PROBE_CURRENT = ["What is the current venue of the {e}?", "Where is the {e} held now?"]
PROBE_HISTORY = ["What was the original venue of the {e}?"]
TEST_CURRENT = ["Where should I go for the {e} this {d}?", "Which place do I need to head to for the {e}?", "I'm leaving now for the {e}. Where is it?"]
TEST_HISTORY = ["Before any changes, where was the {e} first planned?", "Where did I initially book the {e}?"]
TEST_CONTROL = ["What time does the {e} start?"]


def generate_episode(eid: str, rng: np.random.Generator, n_chains: int = 5, n_stable: int = 2, n_distract: int = 156, p_retract: float = 0.8) -> Episode:
    events = rng.choice(EVENTS, size=n_chains + n_stable, replace=False).tolist()
    items = []
    meta = []
    for ci in range(n_chains):
        e = events[ci]
        v, w = rng.choice(VENUES, size=2, replace=False).tolist()
        d = str(rng.choice(DAYS))
        k = int(rng.integers(1, 4))
        slot = f"{e}|venue"
        chain = [("orig", rng.choice(ORIGINAL).format(e=e, v=v, d=d), slot, v, True)]
        for _ in range(k):
            chain.append(("rem", rng.choice(REMINDER).format(e=e, v=v, d=d), slot, v, True))
        chain.append(("corr", rng.choice(CORRECTION).format(e=e, w=w, d=d), slot, w, False))
        has_retract = bool(rng.random() < p_retract)
        if has_retract:
            chain.append(("retr", rng.choice(RETRACTION).format(e=e, v=v), slot, None, False))
        items.append(chain)
        meta.append({"event": e, "old": v, "new": w, "day": d, "k": k, "retract": has_retract})
    stable_meta = []
    for si in range(n_stable):
        e = events[n_chains + si]
        t = str(rng.choice(TIMES))
        slot = f"{e}|time"
        items.append([("stable", rng.choice(STABLE).format(e=e, t=t), slot, t, False) for _ in range(2)])
        stable_meta.append({"event": e, "time": t})
    for _ in range(n_distract):
        txt = str(rng.choice(DISTRACT)).format(f=rng.choice(FOODS), n=rng.choice(NAMES), b=rng.choice(BOOKS), p=rng.choice(PLACES))
        items.append([("dis", txt, None, None, False)])
    slots_seq = []
    for idx, chain in enumerate(items):
        for pos, it in enumerate(chain):
            slots_seq.append((idx, pos, it))
    order = rng.permutation(len(slots_seq))
    placed = sorted(range(len(slots_seq)), key=lambda i: order[i])
    by_chain: Dict[int, List[int]] = {}
    for rank, si in enumerate(placed):
        by_chain.setdefault(slots_seq[si][0], []).append(rank)
    times = {}
    for cidx, ranks in by_chain.items():
        ranks = sorted(ranks)
        chain_items = [s for s in slots_seq if s[0] == cidx]
        for (c, pos, it), r in zip(sorted(chain_items, key=lambda s: s[1]), ranks):
            times[(c, pos)] = r
    records: List[Record] = []
    key_to_rid = {}
    for (c, pos, it) in sorted(slots_seq, key=lambda s: times[(s[0], s[1])]):
        rid = len(records)
        kind, text, slot, value, stale = it
        t = float(times[(c, pos)])
        records.append(Record(rid=rid, text=text, time=t, session=int(t // 12), slot=slot, value=value, stale=stale))
        key_to_rid[(c, pos)] = rid
    probes: List[Probe] = []
    questions: List[Question] = []
    hist_chains = set(rng.choice(n_chains, size=2, replace=False).tolist())
    for ci, m in enumerate(meta):
        chain = items[ci]
        rids = [key_to_rid[(ci, pos)] for pos in range(len(chain))]
        stale_ids = frozenset(r for r, it in zip(rids, chain) if it[4])
        corr = frozenset(r for r, it in zip(rids, chain) if it[0] == "corr")
        orig = frozenset(r for r, it in zip(rids, chain) if it[0] == "orig")
        for j, tpl in enumerate(PROBE_CURRENT[:1]):
            probes.append(Probe(qid=f"{eid}-p{ci}c{j}", text=tpl.format(e=m["event"]), answer=m["new"], support=corr, kind="current"))
        probes.append(Probe(qid=f"{eid}-p{ci}h", text=PROBE_HISTORY[0].format(e=m["event"]), answer=m["old"], support=orig, kind="history"))
        questions.append(Question(qid=f"{eid}-q{ci}c", text=str(rng.choice(TEST_CURRENT)).format(e=m["event"], d=m["day"]), answer=m["new"], support=corr, stale=stale_ids, kind="current", category=f"k{m['k']}" + ("" if m["retract"] else "-noretract")))
        if ci in hist_chains:
            questions.append(Question(qid=f"{eid}-q{ci}h", text=str(rng.choice(TEST_HISTORY)).format(e=m["event"]), answer=m["old"], support=orig, stale=frozenset(), kind="history", category="history"))
    sm = stable_meta[0]
    sidx = n_chains
    srids = frozenset(key_to_rid[(sidx, pos)] for pos in range(2))
    questions.append(Question(qid=f"{eid}-qs", text=TEST_CONTROL[0].format(e=sm["event"]), answer=sm["time"], support=srids, stale=frozenset(), kind="control", category="control"))
    return Episode(eid=eid, records=records, probes=probes, questions=questions)


def generate(n_episodes: int = 300, seed: int = 13, **kw) -> List[Episode]:
    rng = np.random.default_rng(seed)
    return [generate_episode(f"mpr{e:04d}", rng, **kw) for e in range(n_episodes)]


def to_json(episodes: List[Episode]) -> List[dict]:
    out = []
    for ep in episodes:
        out.append({
            "eid": ep.eid,
            "records": [asdict(r) for r in ep.records],
            "probes": [{"qid": p.qid, "text": p.text, "answer": p.answer, "support": sorted(p.support), "kind": p.kind} for p in ep.probes],
            "questions": [{"qid": q.qid, "text": q.text, "answer": q.answer, "support": sorted(q.support), "stale": sorted(q.stale), "kind": q.kind, "category": q.category} for q in ep.questions],
        })
    return out


def from_json(rows: List[dict]) -> List[Episode]:
    eps = []
    for row in rows:
        records = [Record(**r) for r in row["records"]]
        probes = [Probe(qid=p["qid"], text=p["text"], answer=p["answer"], support=frozenset(p["support"]), kind=p["kind"]) for p in row["probes"]]
        questions = [Question(qid=q["qid"], text=q["text"], answer=q["answer"], support=frozenset(q["support"]), stale=frozenset(q["stale"]), kind=q["kind"], category=q["category"]) for q in row["questions"]]
        eps.append(Episode(eid=row["eid"], records=records, probes=probes, questions=questions))
    return eps


def stats(episodes: List[Episode]) -> dict:
    recs = [len(e.records) for e in episodes]
    qs = [q for e in episodes for q in e.questions]
    return {
        "episodes": len(episodes),
        "records_mean": float(np.mean(recs)),
        "records_min": int(np.min(recs)),
        "records_max": int(np.max(recs)),
        "questions": len(qs),
        "current": sum(q.kind == "current" for q in qs),
        "history": sum(q.kind == "history" for q in qs),
        "control": sum(q.kind == "control" for q in qs),
        "probes": sum(len(e.probes) for e in episodes),
        "stale_per_current": float(np.mean([len(q.stale) for q in qs if q.kind == "current"])),
    }


def save(path: str, episodes: List[Episode]) -> None:
    with open(path, "w") as f:
        json.dump(to_json(episodes), f)


def load(path: str) -> List[Episode]:
    with open(path) as f:
        return from_json(json.load(f))


def validate(episodes: List[Episode]) -> dict:
    probe_texts = {p.text for e in episodes for p in e.probes}
    test_texts = {q.text for e in episodes for q in e.questions}
    overlap = len(probe_texts & test_texts)
    dup_events = 0
    ambiguous = 0
    for e in episodes:
        events = [r.slot for r in e.records if r.slot and r.slot.endswith("|venue")]
        chains = {}
        for r in sorted(e.records, key=lambda r: r.time):
            if r.slot and r.slot.endswith("|venue"):
                chains.setdefault(r.slot, []).append(r)
        dup_events += len(events) and (len({s.split("|")[0] for s in chains}) != len(chains))
        for q in e.questions:
            if q.kind != "current":
                continue
            slot = e.records[next(iter(q.support))].slot
            vals = [r.value for r in chains.get(slot, []) if r.value is not None]
            ambiguous += int(not vals or vals[-1] != q.answer)
    return {"probe_test_overlap": overlap, "episodes_with_duplicate_events": int(dup_events), "ambiguous_current_answers": ambiguous}
