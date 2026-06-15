"""Retrieval capability — semantic cosine + graph primitives + entity resolution.
Lesson-agnostic: it knows nothing about lessons. Reasoning DRIVES it."""
from .retriever import Retrieval

__all__ = ["Retrieval"]
