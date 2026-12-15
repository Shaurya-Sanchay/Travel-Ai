"""Shared state passed between every node of the travel graph."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage


def _merge_timings(existing: dict[str, int] | None, update: dict[str, int] | None) -> dict[str, int]:
    return {**(existing or {}), **(update or {})}


class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    guide_context: str
    guide_citations: list[dict]
    use_rag: bool
    itinerary: str
    map_points: list[dict]
    timings_ms: Annotated[dict[str, int], _merge_timings]
    llm_calls: int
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
        "itinerary": "",
        "map_points": [],
        "timings_ms": {},
        "llm_calls": 0,
    }
