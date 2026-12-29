"""Complementary retrieval-augmented baseline (explicitly retrieval-enabled)."""

from .rag import LexicalRetriever, evaluate_rag_baseline

__all__ = ["LexicalRetriever", "evaluate_rag_baseline"]
