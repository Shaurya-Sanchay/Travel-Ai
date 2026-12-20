"""Combines flight, hotel and weather results into a day-by-day itinerary."""

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.prompts import ITINERARY_AGENT_PROMPT, ITINERARY_SYSTEM_PROMPT
from src.clients.llm import get_llm
from src.graph.state import TravelState
from src.utils.async_utils import bump_llm_calls, sanitize_untrusted_text, truncate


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

    response = get_llm().invoke([
        SystemMessage(content=ITINERARY_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": bump_llm_calls(state),
    }
