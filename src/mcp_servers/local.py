"""
Local MCP servers, spawned as stdio child processes.

* aviationstack - third party server run via `uvx aviationstack-mcp`
* weather       - our own server in this package (weather_server.py)
"""

import asyncio
import json
import os

import requests

from src.clients.cache import async_cached
from src.config.settings import (
    CACHE_TTL_AIRLINES,
    CACHE_TTL_AIRPORTS,
    CACHE_TTL_FORECAST,
    CACHE_TTL_WEATHER,
)
from src.mcp_servers.config import (
    WEATHER_SERVER_PATH,
    load_tools,
    require_tools,
)

AVIATION_SERVER_NAME = "aviationstack"
WEATHER_SERVER_NAME = "weather"

CURRENT_WEATHER_TOOL = "get_current_weather"
FORECAST_TOOL = "get_forecast"


# Reference data that effectively never changes, so it is worth a long TTL.
LONG_LIVED_AVIATION_TOOLS = {
    "list_airports": CACHE_TTL_AIRPORTS,
    "list_airlines": CACHE_TTL_AIRLINES,
}


# =========================
# AviationStack
# =========================

_aviation_tools: dict = {}


async def _get_aviation_tools() -> dict:
    global _aviation_tools

    if _aviation_tools:
        return _aviation_tools

    tools = await load_tools(AVIATION_SERVER_NAME)

    if not tools:
        raise RuntimeError(
            "AviationStack MCP connected but returned no tools."
        )

    _aviation_tools = tools

    return _aviation_tools


_AVIATION_ENDPOINT_MAP = {
    "list_airports": "airports",
    "list_airlines": "airlines",
    "get_flights": "flights",
}


def _aviation_in_process(tool_name: str, tool_args: dict | None = None) -> str:
    """Lightweight REST call avoiding heavy uvx Python 3.13 child processes on tight-RAM hosts."""

    endpoint = _AVIATION_ENDPOINT_MAP.get(tool_name)
    api_key = (os.getenv("AVIATIONSTACK_API_KEY") or "").strip()
    if not endpoint:
        return json.dumps({"ok": False, "error": f"Unknown AviationStack tool: {tool_name}"})
    if not api_key:
        return json.dumps({"ok": False, "context": endpoint, "error": "AVIATIONSTACK_API_KEY not configured"})

    params = {"access_key": api_key, "limit": 25, **(tool_args or {})}
    try:
        resp = requests.get(f"https://api.aviationstack.com/v1/{endpoint}", params=params, timeout=8)
        payload = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        if resp.status_code != 200 or (isinstance(payload, dict) and payload.get("error")):
            err = (payload.get("error") or {}) if isinstance(payload, dict) else {}
            msg = err.get("message") or err.get("info") or f"HTTP {resp.status_code}"
            code = err.get("code") or "api_error"
            return json.dumps({"ok": False, "context": f"fetching {endpoint}", "error": f"{code}: {msg}"})
        return json.dumps(payload, default=str)[:4000]
    except Exception as error:
        return json.dumps({"ok": False, "context": f"fetching {endpoint}", "error": str(error)})


async def _aviation_call(tool_name: str, tool_args: dict | None = None):
    if os.getenv("MCP_AVIATION_STDIO", "false").lower() not in ("true", "1", "yes"):
        return await asyncio.to_thread(_aviation_in_process, tool_name, tool_args)

    tools = await _get_aviation_tools()

    tool = tools.get(tool_name)

    if tool is None:
        available = ", ".join(sorted(tools)) or "none"

        raise ValueError(
            f"AviationStack tool '{tool_name}' was not found. "
            f"Available tools: {available}"
        )

    return await tool.ainvoke(tool_args or {})


@async_cached(prefix="aviation:reference", ttl=CACHE_TTL_AIRPORTS)
async def _aviation_call_cached(tool_name: str, tool_args: dict | None = None):
    return await _aviation_call(tool_name, tool_args)


async def aviation_mcp_call(tool_name: str, tool_args: dict | None = None):
    """
    Call an AviationStack tool.

    Reference lookups (airports, airlines) are cached for a week. Live
    flight status is never cached, since stale data would be misleading.
    """

    if tool_name in LONG_LIVED_AVIATION_TOOLS:
        return await _aviation_call_cached(tool_name, tool_args)

    return await _aviation_call(tool_name, tool_args)


# =========================
# Weather
# =========================

_weather_tools: dict = {}


async def _get_weather_tools() -> dict:
    global _weather_tools

    if _weather_tools:
        return _weather_tools

    if not WEATHER_SERVER_PATH.exists():
        raise FileNotFoundError(
            f"Weather MCP server file was not found: {WEATHER_SERVER_PATH}"
        )

    tools = await load_tools(WEATHER_SERVER_NAME)

    require_tools(
        WEATHER_SERVER_NAME,
        tools,
        CURRENT_WEATHER_TOOL,
        FORECAST_TOOL,
    )

    _weather_tools = tools

    return _weather_tools


@async_cached(prefix="weather:current", ttl=CACHE_TTL_WEATHER)
async def weather_mcp_search(city: str):
    """Current conditions. Runs in-process by default to avoid subprocess RAM overhead."""

    if os.getenv("MCP_WEATHER_STDIO", "false").lower() in ("true", "1", "yes"):
        tools = await _get_weather_tools()
        return await tools[CURRENT_WEATHER_TOOL].ainvoke({"city": city})

    from src.mcp_servers.weather_server import get_current_weather

    return await asyncio.to_thread(get_current_weather, city)


@async_cached(prefix="weather:forecast", ttl=CACHE_TTL_FORECAST)
async def forecast_mcp_search(city: str):
    """Multi-day forecast. OpenWeather only refreshes this hourly anyway."""

    if os.getenv("MCP_WEATHER_STDIO", "false").lower() in ("true", "1", "yes"):
        tools = await _get_weather_tools()
        return await tools[FORECAST_TOOL].ainvoke({"city": city})

    from src.mcp_servers.weather_server import get_forecast

    return await asyncio.to_thread(get_forecast, city)
