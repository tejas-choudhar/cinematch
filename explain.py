"""Builds the 'Why this movie?' explanation shown on each result card.

Layers (each is optional, so the panel degrades gracefully):
  * summary - shared genres and shared TMDB themes (keywords)
  * terms   - shared plot words found by the TF-IDF model
  * pair    - the most similar pair of sentences (only with the semantic encoder)
All text is returned raw; app.py escapes it before rendering.
"""
import re
from typing import Callable, Dict, List, Optional

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str, limit: int = 12) -> List[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(" ".join((text or "").split()))]
    return [s for s in parts if len(s) > 25][:limit]


def _list(items: List[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _closest_pair(seed_text: str, other_text: str, encode: Callable) -> Optional[Dict[str, str]]:
    a, b = _sentences(seed_text), _sentences(other_text)
    if not a or not b:
        return None
    try:
        vecs = np.asarray(encode(a + b))
    except Exception:  # explanation is a bonus; never break the results page
        return None
    va, vb = vecs[:len(a)], vecs[len(a):]
    sims = va @ vb.T
    i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
    if sims[i, j] < 0.35:
        return None
    return {"seed": a[i], "other": b[j]}


def build_explanation(seed: dict, result: dict, genres: dict, seed_kw: list,
                      other_kw: list, encode: Optional[Callable] = None) -> dict:
    parts = []
    shared_genres = [genres[g] for g in seed.get("genre_ids", [])
                     if g in result.get("genre_ids", []) and g in genres]
    if shared_genres:
        parts.append(f"Both are {_list(shared_genres[:3])}.")

    other = {k.lower() for k in other_kw}
    shared_kw = [k for k in seed_kw if k.lower() in other][:5]
    if shared_kw:
        parts.append(f"They share the themes {_list(shared_kw)}.")

    terms = list(result.get("shared_terms") or [])
    pair = _closest_pair(seed.get("overview", ""), result.get("overview", ""), encode) if encode else None
    return {"summary": " ".join(parts), "terms": terms, "pair": pair,
            "empty": not (parts or terms or pair)}
