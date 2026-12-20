"""Wires the agents together into the LangGraph workflow."""

from functools import lru_cache
import re

from langgraph.graph import END, START, StateGraph

from src.agents.final_agent import final_agent
from src.agents.flight_agent import flight_agent
from src.agents.hotel_agent import hotel_agent
from src.agents.itinerary_agent import itinerary_agent
from src.agents.weather_agent import weather_agent
from src.clients.checkpointer import get_checkpointer
from src.config.session import require, resolve_database_url
from src.geo.stops import map_stops_node
from src.graph.state import TravelState
from src.rag.guide_node import destination_guide_node

_ITINERARY_EDIT_RE = re.compile(
    r"\b(change|edit|modify|update|adjust|cheaper|budget|add|remove|replace|swap|replan|"
    r"extend|shorten|day\s*\d+|more|less|instead|include|skip|rearrange)\b",
    re.IGNORECASE,
)


def is_itinerary_edit_query(query: str) -> bool:
    """Return True when a follow-up asks to revise the itinerary/stops rather than Q&A."""

    return bool(_ITINERARY_EDIT_RE.search(query or ""))


def route_entry(state: TravelState) -> str:
    """Route follow-ups directly to itinerary edit or final Q&A instead of re-running MCP tools."""

    if state.get("is_followup") and state.get("itinerary"):
        query = state.get("user_query", "")
        return "followup_itinerary" if is_itinerary_edit_query(query) else "followup_qa"
    return "full_pipeline"


def prepare_research(state: TravelState) -> dict:
    """Entry fan-out node for running independent research agents in parallel."""

    _ = state
    return {}


def build_graph() -> StateGraph:
    """Build the uncompiled graph. Parallelizes flights, hotels, weather, and guide RAG+."""

    graph = StateGraph(TravelState)

    graph.add_node("prepare_research", prepare_research)
    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("weather_agent", weather_agent)
    graph.add_node("destination_guide", destination_guide_node)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("map_stops", map_stops_node)
    graph.add_node("final_agent", final_agent)

    graph.add_conditional_edges(
        START,
        route_entry,
        {
            "full_pipeline": "prepare_research",
            "followup_itinerary": "itinerary_agent",
            "followup_qa": "final_agent",
        },
    )
    graph.add_edge("prepare_research", "flight_agent")
    graph.add_edge("prepare_research", "hotel_agent")
    graph.add_edge("prepare_research", "weather_agent")
    graph.add_edge("prepare_research", "destination_guide")

    graph.add_edge("flight_agent", "itinerary_agent")
    graph.add_edge("hotel_agent", "itinerary_agent")
    graph.add_edge("weather_agent", "itinerary_agent")
    graph.add_edge("destination_guide", "itinerary_agent")

    graph.add_edge("itinerary_agent", "map_stops")
    graph.add_edge("map_stops", "final_agent")
    graph.add_edge("final_agent", END)

    return graph


@lru_cache(maxsize=4)
def _compiled_graph(database_url: str):
    return build_graph().compile(checkpointer=get_checkpointer(database_url))


def get_travel_graph():
    """
    Compile the graph against whichever database the current session
    resolves to. One compiled graph is cached per distinct URL.
    """

    require("DATABASE_URL")

    return _compiled_graph(resolve_database_url())
