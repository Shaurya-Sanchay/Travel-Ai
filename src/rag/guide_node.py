"""LangGraph node that retrieves destination guide snippets before itinerary planning."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

from langchain_core.messages import AIMessage

from src.config import settings
from src.rag.retriever import get_kb_index, retrieve_destination_guide
from src.rl.bandit import extract_context_features, get_bandit, new_decision_id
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
            "rl_decision_id": "",
            "rl_arm": "",
            "rl_features": [],
            "timings_ms": {"guide_ms": int((time.perf_counter() - started) * 1000)},
            "messages": [AIMessage(content="Destination guide skipped (RAG disabled).")],
        }

    user_query = state.get("user_query", "")
    destination: Optional[str] = None
    try:
        destination = _extract_destination(user_query) if user_query else None
    except Exception as error:
        logger.warning("Destination extraction failed in guide node: %s", error)

    rl_decision_id = ""
    rl_arm = ""
    rl_features: list[float] = []
    retrieve_kwargs: dict = {}

    if settings.RL_ENABLED:
        try:
            index = get_kb_index()
            in_kb = bool(index and destination and index._match_city(destination))
            rl_features = extract_context_features(user_query, destination, in_kb=in_kb)
            arm, _ = get_bandit().select_arm(rl_features)
            rl_arm = arm.name
            rl_decision_id = new_decision_id()
            retrieve_kwargs = {
                "top_k": arm.top_k,
                "bm25_weight": arm.bm25_weight,
                "dense_weight": arm.dense_weight,
                "force_tavily": arm.force_tavily,
            }
        except Exception as error:
            logger.warning("RL bandit arm selection failed; using defaults: %s", error)

    warnings: list[str] = []
    try:
        result = retrieve_destination_guide(
            user_query,
            destination=destination,
            **retrieve_kwargs,
        )
        guide_context = result["snippets_text"]
        guide_citations = result["citations"]
        extra_calls = result.get("llm_calls_used", 0)
    except Exception as error:
        logger.warning("Destination guide retrieval failed: %s", error)
        warnings.append(f"Destination guide step failed ({error}); planning without guide notes.")
        guide_context = ""
        guide_citations = []
        extra_calls = 0

    elapsed_ms = int((time.perf_counter() - started) * 1000)

    return {
        "guide_context": guide_context,
        "guide_citations": guide_citations,
        "rl_decision_id": rl_decision_id,
        "rl_arm": rl_arm,
        "rl_features": rl_features,
        "timings_ms": {"guide_ms": elapsed_ms},
        "warnings": warnings,
        "messages": [AIMessage(content="Destination guide context retrieved.")],
        "llm_calls": bump_llm_calls(state, extra_calls),
    }
