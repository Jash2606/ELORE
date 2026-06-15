"""Local embeddings + numpy cosine. Backends: 'hashing' (pure numpy, offline,
deterministic) or 'sbert' (sentence-transformers). Brute-force cosine; no vector DB."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .config import EMBED_BACKEND, EMBED_DIM, SBERT_MODEL

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._\-]*")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def hash_token(tok: str) -> int:
    h = 2166136261
    for ch in tok:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _hash_embed_one(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    toks = _tokens(text)
    grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    for g in grams:
        vec[hash_token(g) % dim] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class Embedder:
    def __init__(self, backend: str | None = None, dim: int = EMBED_DIM):
        self.backend = backend or EMBED_BACKEND
        self.dim = dim
        self._sbert = None
        if self.backend == "sbert":
            from sentence_transformers import SentenceTransformer
            self._sbert = SentenceTransformer(SBERT_MODEL)
            self.dim = self._sbert.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.backend == "sbert":
            return np.asarray(self._sbert.encode(texts, normalize_embeddings=True), dtype=np.float32)
        return (np.vstack([_hash_embed_one(t, self.dim) for t in texts])
                if texts else np.zeros((0, self.dim), dtype=np.float32))

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    @staticmethod
    def to_blob(vec: np.ndarray) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def from_blob(blob: bytes, dim: int) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32).reshape(dim)


def cosine_topk(query: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    if matrix.shape[0] == 0:
        return []
    sims = matrix @ query
    k = min(k, sims.shape[0])
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(int(i), float(sims[i])) for i in idx]


@lru_cache(maxsize=1)
def default_embedder() -> Embedder:
    return Embedder()
