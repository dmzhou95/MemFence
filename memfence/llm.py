import hashlib
import json
import os
import re
import sqlite3
import string
import time
from typing import List, Optional, Sequence

from .prompts import JUDGE_SYSTEM, JUDGE_TEMPLATE, READER_SYSTEM, READER_TEMPLATE, format_records


class ChatClient:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key: Optional[str] = None, temperature: float = 0.0, max_tokens: int = 64, cache_path: Optional[str] = None, timeout: int = 120, retries: int = 5):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.db = None
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            self.db = sqlite3.connect(cache_path)
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")

    def _key(self, messages) -> str:
        payload = json.dumps([self.model, self.temperature, self.max_tokens, messages], sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: List[dict]) -> str:
        key = self._key(messages)
        if self.db is not None:
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
            if row:
                return row[0]
        import requests

        body = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens, "seed": 0}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last = None
        for attempt in range(self.retries):
            try:
                resp = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
                if self.db is not None:
                    self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, text))
                    self.db.commit()
                return text
            except Exception as exc:
                last = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"chat request failed: {last}")


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


class Reader:
    def __init__(self, client: ChatClient):
        self.client = client

    def answer(self, question: str, records, ids: Sequence[int], now: str = "") -> str:
        prompt = READER_TEMPLATE.format(records=format_records(records, ids), now=now, question=question)
        return self.client.chat([{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": prompt}])


class Judge:
    def __init__(self, client: Optional[ChatClient] = None):
        self.client = client

    def correct(self, question: str, gold: str, pred: str) -> bool:
        if self.client is None:
            g, p = normalize_answer(gold), normalize_answer(pred)
            return bool(g) and (g == p or g in p.split(" or ")[0])
        prompt = JUDGE_TEMPLATE.format(question=question, gold=gold, pred=pred)
        out = self.client.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}])
        return out.strip().lower().startswith("yes")


class RuleReader:
    def answer(self, question: str, records, ids: Sequence[int], now: str = "") -> str:
        votes = {}
        cancelled = set()
        latest = {}
        for rid in sorted(ids, key=lambda i: (records[i].time, i)):
            r = records[rid]
            if r.slot is None:
                continue
            if r.value is None:
                cancelled.add(r.slot)
                continue
            votes.setdefault(r.slot, {}).setdefault(r.value, 0)
            votes[r.slot][r.value] += 1
            latest[r.slot] = r.value
        slots = [s for s in votes if s.split("|")[0].lower() in question.lower()]
        if not slots:
            return "I don't know"
        slot = slots[0]
        if slot in cancelled or len(votes[slot]) == 1:
            return latest[slot]
        return max(votes[slot].items(), key=lambda kv: (kv[1], kv[0] == latest[slot]))[0]
