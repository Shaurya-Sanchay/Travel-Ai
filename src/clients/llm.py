"""Groq chat model with fallback model on rate limits, resolved per session."""

from functools import lru_cache

from langchain_groq import ChatGroq

from src.config.session import require, resolve_groq_api_key
from src.config.settings import GROQ_FALLBACK_MODEL, GROQ_MODEL


@lru_cache(maxsize=8)
def _build_single_llm(model: str, api_key: str) -> ChatGroq:
    return ChatGroq(model=model, api_key=api_key, max_retries=1, request_timeout=30)


def get_llm():
    """
    The key comes from the current session if one supplied it, otherwise
    from the server's .env. Attaches a secondary Groq model as fallback on 429s.
    """

    require("GROQ_API_KEY")
    api_key = resolve_groq_api_key()
    primary = _build_single_llm(GROQ_MODEL, api_key)
    if GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL != GROQ_MODEL:
        fallback = _build_single_llm(GROQ_FALLBACK_MODEL, api_key)
        return primary.with_fallbacks([fallback])
    return primary
