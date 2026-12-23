"""Finds hotel options for the destination through the Tavily MCP server."""

from langchain_core.messages import AIMessage

from src.agents.prompts import HOTEL_SEARCH_QUERY
from src.graph.state import TravelState
from src.mcp_servers.remote import tavily_mcp_search
from src.utils.async_utils import bump_llm_calls, run_async, sanitize_untrusted_text


def hotel_agent(state: TravelState):
    query = HOTEL_SEARCH_QUERY.format(user_query=state["user_query"])
    warnings: list[str] = []

    try:
        raw_results = run_async(tavily_mcp_search(query))
        hotel_results = sanitize_untrusted_text(raw_results, 3000)
        if not hotel_results.strip():
            warnings.append("Hotels: live stay search returned no results; continuing with general areas.")
            hotel_results = "Live stay listings unavailable (continued with warning)."
    except Exception as e:
        warnings.append(f"Hotels step failed ({e}); continuing without live hotel listings.")
        hotel_results = f"Hotel information unavailable (continued with warning): {e}"

    return {
        "hotel_results": hotel_results,
        "warnings": warnings,
        "messages": [
            AIMessage(content="Hotel information fetched.")
        ],
        "llm_calls": bump_llm_calls(state),
    }
