"""Turns the user query into concrete flight guidance using AviationStack MCP."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.prompts import FLIGHT_AGENT_PROMPT, FLIGHT_SYSTEM_PROMPT
from src.clients.llm import get_llm
from src.config.settings import (
    AIRLINE_DATA_CHAR_LIMIT,
    AIRPORT_DATA_CHAR_LIMIT,
)
from src.graph.state import TravelState
from src.mcp_servers.local import aviation_mcp_call
from src.utils.async_utils import bump_llm_calls, run_async, truncate


def flight_agent(state: TravelState):
    query = state["user_query"]
    warnings: list[str] = []

    airports: object = "Airports directory unavailable."
    airlines: object = "Airlines directory unavailable."
    try:
        airports = run_async(aviation_mcp_call("list_airports"))
        airlines = run_async(aviation_mcp_call("list_airlines"))
        raw_combo = f"{airports} {airlines}".lower()
        if "access_restricted" in raw_combo or '"ok": false' in raw_combo:
            warnings.append(
                "Flights: AviationStack directory restricted on free tier; using general airline/airport knowledge."
            )
    except Exception as error:
        warnings.append(f"Flights: live directory lookup failed ({error}); using general airline/airport knowledge.")

    try:
        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=truncate(airports, AIRPORT_DATA_CHAR_LIMIT),
            airline_data=truncate(airlines, AIRLINE_DATA_CHAR_LIMIT),
        )

        response = get_llm().invoke([
            SystemMessage(content=FLIGHT_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        flight_data = response.content
    except Exception as e:
        warnings.append(f"Flights step failed ({e}); continuing without flight details.")
        flight_data = f"Flight information unavailable (continued with warning): {e}"

    return {
        "flight_results": flight_data,
        "warnings": warnings,
        "messages": [
            AIMessage(content="Flight recommendations generated")
        ],
        "llm_calls": bump_llm_calls(state),
    }
