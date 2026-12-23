"""Pulls the destination out of a free-form travel query."""

import re

from src.agents.prompts import DESTINATION_EXTRACTION_PROMPT
from src.clients.cache import cached
from src.clients.llm import get_llm
from src.config.settings import CACHE_TTL_DESTINATION

_DEST_RE = re.compile(
    r"\b(?:to|in|visit|visiting|for)\s+([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,2})"
    r"(?=\s+(?:from|in|on|for|departing|by|with|under|next|this|,|\.)|$)",
)


def _heuristic_destination(query: str) -> str:
    match = _DEST_RE.search(query or "")
    if match:
        return match.group(1).strip()
    words = [w.strip(".,!?") for w in (query or "").split() if len(w.strip(".,!?")) > 2]
    return words[-1] if words else "Paris"


@cached(prefix="destination", ttl=CACHE_TTL_DESTINATION)
def extract_destination(query: str) -> str:
    """
    Cached: the same query always maps to the same destination, so this
    LLM call is pure overhead on a repeat. Falls back to heuristic regex if LLM fails.
    """

    try:
        prompt = DESTINATION_EXTRACTION_PROMPT.format(query=query)
        response = get_llm().invoke(prompt)
        extracted = (response.content or "").strip()
        if extracted:
            return extracted
    except Exception:
        pass
    return _heuristic_destination(query)
