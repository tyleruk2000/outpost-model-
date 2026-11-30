"""Versioned source and relevance records for the embedding lessons."""

from .corpus import PairBundle, eligible_candidates
from .store import load_pair_bundle

__all__ = ["PairBundle", "eligible_candidates", "load_pair_bundle"]
