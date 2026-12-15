"""LangGraph node that retrieves destination guide snippets before itinerary planning."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

from langchain_core.messages import AIMessage

from src.rag.retriever import retrieve_destination_guide
from src.utils.async_utils import bump_llm_calls

if TYPE_CHECKING:
    from src.graph.state import TravelState

logger = logging.getLogger(__name__)


def _extract_destination(user_query: str) -> Optional[str]:
    from src.agents.destination import extract_destination

    return extract_destination(user_query)


def destination_guide_node(state: TravelState) -> dict:
    """Retrieve cited destination snippets using hybrid RAG+ (unless use_rag is False)."""

    started = time.perf_counter()

    if not state.get("use_rag", True):
        return {
            "guide_context": "",
            "guide_citations": [],
            "timings_ms": {"guide_ms": int((time.perf_counter() - started) * 1000)},
            "messages": [AIMessage(content="Destination guide skipped (RAG disabled).")],
        }

    user_query = state.get("user_query", "")
    destination: Optional[str] = None
    try:
        destination = _extract_destination(user_query) if user_query else None
    except Exception as error:
        logger.warning("Destination extraction failed in guide node: %s", error)

    try:
        result = retrieve_destination_guide(user_query, destination=destination)
        guide_context = result["snippets_text"]
        guide_citations = result["citations"]
        extra_calls = result.get("llm_calls_used", 0)
    except Exception as error:
        logger.warning("Destination guide retrieval failed: %s", error)
        guide_context = ""
        guide_citations = []
        extra_calls = 0

    elapsed_ms = int((time.perf_counter() - started) * 1000)

    return {
        "guide_context": guide_context,
        "guide_citations": guide_citations,
        "timings_ms": {"guide_ms": elapsed_ms},
        "messages": [AIMessage(content="Destination guide context retrieved.")],
        "llm_calls": bump_llm_calls(state, extra_calls),
    }
