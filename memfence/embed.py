import hashlib
import os
from typing import List, Optional, Sequence

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


class Encoder:
    def __init__(self, name: str = "BAAI/bge-base-en-v1.5", device: Optional[str] = None, cache_dir: Optional[str] = None, batch_size: int = 64, query_prefix: str = "Represent this sentence for searching relevant passages: "):
        self.name = name
        self.device = device
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._model = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    def _cache_path(self, texts: Sequence[str], tag: str) -> Optional[str]:
        if not self.cache_dir:
            return None
        h = hashlib.sha1((self.name + tag + "\x00".join(texts)).encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{h}.npy")

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        texts = [self.query_prefix + t for t in texts] if is_query else list(texts)
        path = self._cache_path(texts, "q" if is_query else "d")
        if path and os.path.exists(path):
            return np.load(path)
        model = self._load()
        emb = model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        emb = _normalize(np.asarray(emb, dtype=np.float32))
        if path:
            np.save(path, emb)
        return emb


class TfidfEncoder:
    def __init__(self, max_features: int = 4096):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
        self.fitted = False

    def fit(self, texts: Sequence[str]) -> "TfidfEncoder":
        self.vec.fit(list(texts))
        self.fitted = True
        return self

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        if not self.fitted:
            self.fit(texts)
        x = self.vec.transform(list(texts)).toarray().astype(np.float32)
        return _normalize(x)


def build_encoder(cfg: dict):
    kind = cfg.get("encoder_backend", "sentence-transformers")
    if kind == "tfidf":
        return TfidfEncoder()
    return Encoder(name=cfg.get("encoder", "BAAI/bge-base-en-v1.5"), device=cfg.get("device"), cache_dir=cfg.get("cache_dir"))


def record_scores(encoder, record_texts: List[str], query_texts: List[str]) -> np.ndarray:
    if isinstance(encoder, TfidfEncoder) and not encoder.fitted:
        encoder.fit(list(record_texts) + list(query_texts))
    r = encoder.encode(record_texts, is_query=False)
    q = encoder.encode(query_texts, is_query=True)
    return q @ r.T
