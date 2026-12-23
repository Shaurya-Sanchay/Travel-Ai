"""Formats everything the other agents produced into the user-facing answer."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.prompts import (
    FINAL_AGENT_PROMPT,
    FINAL_SYSTEM_PROMPT,
    FOLLOWUP_QA_PROMPT,
    FOLLOWUP_SYSTEM_PROMPT,
)
from src.clients.llm import get_llm
from src.graph.state import TravelState
from src.utils.async_utils import bump_llm_calls, truncate


def _compact_sources(state: TravelState) -> str:
    citations = state.get("guide_citations") or []
    if citations:
        return "\n".join(
            f"[{c['id']}] {c['label']}" + (f" ({c['url']})" if c.get("url") else "")
            for c in citations
        )
    return truncate(state.get("guide_context") or "None available.", 1200)


def _fallback_final_answer(state: TravelState, error: Exception) -> str:
    itinerary = (state.get("itinerary") or "").strip()
    sources = _compact_sources(state)
    sections = [
        f"> Note: Final formatting step encountered an issue ({error}). Showing compiled plan below.",
        itinerary or "No structured itinerary was generated.",
    ]
    if sources and sources != "None available.":
        sections.append(f"## Sources\n{sources}")
    return "\n\n".join(sections)


def final_agent(state: TravelState):
    from src.graph.graph import is_itinerary_edit_query

    is_qa_followup = bool(
        state.get("is_followup")
        and state.get("itinerary")
        and not is_itinerary_edit_query(state.get("user_query", ""))
    )

    if is_qa_followup:
        system_msg = FOLLOWUP_SYSTEM_PROMPT
        prompt = FOLLOWUP_QA_PROMPT.format(
            user_query=state["user_query"],
            flight_results=truncate(state.get("flight_results", ""), 1000),
            hotel_results=truncate(state.get("hotel_results", ""), 1200),
            weather_results=truncate(state.get("weather_results", ""), 800),
            guide_context=_compact_sources(state),
            itinerary=truncate(state.get("itinerary", ""), 2800),
        )
    else:
        system_msg = FINAL_SYSTEM_PROMPT
        prompt = FINAL_AGENT_PROMPT.format(
            user_query=state["user_query"],
            flight_results=truncate(state.get("flight_results", ""), 1800),
            hotel_results=truncate(state.get("hotel_results", ""), 2200),
            weather_results=truncate(state.get("weather_results", ""), 1000),
            guide_context=_compact_sources(state),
            itinerary=truncate(state.get("itinerary", ""), 4500),
        )

    warnings: list[str] = []
    try:
        response = get_llm().invoke([
            SystemMessage(content=system_msg),
            HumanMessage(content=prompt),
        ])
    except Exception as error:
        warnings.append(f"Final formatter step failed ({error}); showing compiled draft directly.")
        response = AIMessage(content=_fallback_final_answer(state, error))

    return {
        "warnings": warnings,
        "messages": [response],
        "llm_calls": bump_llm_calls(state),
    }
