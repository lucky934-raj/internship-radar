"""Sentence embeddings for listings and resumes.

all-MiniLM-L6-v2 gives 384-dim vectors and runs fine on a laptop CPU.
Vectors are L2-normalised, so cosine similarity = dot product.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from .config import settings
from .models import Listing


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer  # imported lazily: heavy

    return SentenceTransformer(settings.embed_model)


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    return _model().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


def listing_text(listing: Listing) -> str:
    """What we embed for a listing: title + skills + a slice of the description."""
    parts = [listing.title, listing.company, ", ".join(listing.skills), listing.description[:2000]]
    return "\n".join(p for p in parts if p)
