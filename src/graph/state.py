"""Shared state passed between every node of the travel graph."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage


def _merge_timings(existing: dict[str, int] | None, update: dict[str, int] | None) -> dict[str, int]:
    return {**(existing or {}), **(update or {})}


def _merge_warnings(existing: list[str] | None, update: list[str] | None) -> list[str]:
    merged = list(existing or [])
    for item in update or []:
        text = str(item or "").strip()
        if text and text not in merged:
            merged.append(text)
    return merged


class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    guide_context: str
    guide_citations: list[dict]
    use_rag: bool
    rl_decision_id: str
    rl_arm: str
    rl_features: list[float]
    itinerary: str
    map_points: list[dict]
    pending_stops: list[dict]
    extracted_stops_count: int
    is_followup: bool
    timings_ms: Annotated[dict[str, int], _merge_timings]
    warnings: Annotated[list[str], _merge_warnings]
    llm_calls: Annotated[int, operator.add]
    weather_results: str


def initial_state(user_query: str, use_rag: bool = True) -> TravelState:
    """Build the empty state the graph starts from."""

    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "guide_context": "",
        "guide_citations": [],
        "use_rag": use_rag,
        "rl_decision_id": "",
        "rl_arm": "",
        "rl_features": [],
        "itinerary": "",
        "map_points": [],
        "pending_stops": [],
        "extracted_stops_count": 0,
        "is_followup": False,
        "timings_ms": {},
        "warnings": [],
        "llm_calls": 0,
    }
