"""Combines flight, hotel and weather results into a day-by-day itinerary."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.prompts import ITINERARY_AGENT_PROMPT, ITINERARY_SYSTEM_PROMPT
from src.clients.llm import get_llm
from src.graph.state import TravelState
from src.utils.async_utils import bump_llm_calls, sanitize_untrusted_text, truncate


def _fallback_itinerary(state: TravelState, error: Exception) -> str:
    query = state.get("user_query", "your trip")
    parts = [f"## Fallback Trip Outline\n\n*Automatic itinerary generation degraded ({error}). Compiled from completed steps below.*"]
    for label, key in (
        ("Flight Notes", "flight_results"),
        ("Stay Notes", "hotel_results"),
        ("Weather Outlook", "weather_results"),
        ("Destination Guide Notes", "guide_context"),
    ):
        val = (state.get(key) or "").strip()
        if val:
            parts.append(f"### {label}\n{truncate(val, 900)}")
    if len(parts) == 1:
        parts.append(f"Request: {query}")
    return "\n\n".join(parts)


def itinerary_agent(state: TravelState):
    raw_guide = sanitize_untrusted_text(state.get("guide_context") or "None available.", 2600)
    guide_context = f"<external_travel_data>\n{raw_guide}\n</external_travel_data>"
    if state.get("is_followup") and state.get("itinerary"):
        prior = truncate(state["itinerary"], 2200)
        guide_context = f"{guide_context}\n\nExisting Itinerary (revise per User Query):\n{prior}"

    prompt = ITINERARY_AGENT_PROMPT.format(
        user_query=state["user_query"],
        flight_results=sanitize_untrusted_text(state.get("flight_results", ""), 1800),
        hotel_results=sanitize_untrusted_text(state.get("hotel_results", ""), 2200),
        weather_results=sanitize_untrusted_text(state.get("weather_results", ""), 1000),
        guide_context=guide_context,
    )

    warnings: list[str] = []
    try:
        response = get_llm().invoke([
            SystemMessage(content=ITINERARY_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        itinerary_text = response.content
        msg = response
    except Exception as error:
        warnings.append(f"Itinerary step failed ({error}); compiled fallback outline from available data.")
        itinerary_text = _fallback_itinerary(state, error)
        msg = AIMessage(content=itinerary_text)

    return {
        "itinerary": itinerary_text,
        "warnings": warnings,
        "messages": [msg],
        "llm_calls": bump_llm_calls(state),
    }
