"""Retrieval engines: BM25, FAISS dense bi-encoder, and Hybrid RRF with hard-constraint filtering."""

from .bm25 import BM25CatalogIndex
from .faiss_dense import DenseCatalogIndex
from .hybrid_rrf import filter_candidates_by_constraints, reciprocal_rank_fusion

__all__ = [
    "BM25CatalogIndex",
    "DenseCatalogIndex",
    "filter_candidates_by_constraints",
    "reciprocal_rank_fusion",
]
