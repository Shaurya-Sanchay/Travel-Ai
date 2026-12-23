"""Extract structured itinerary stops with Groq and geocode them for the map."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.clients.llm import get_llm
from src.config import settings
from src.geo.geocode import geocode_within_destination, get_cached_place, haversine_km
from src.utils.async_utils import bump_llm_calls, truncate

if TYPE_CHECKING:
    from src.graph.state import TravelState

logger = logging.getLogger(__name__)

VALID_CATEGORIES = {"sight", "food", "hotel", "transit", "activity", "other"}
MAX_MAP_STOPS = 12

STOPS_SYSTEM_PROMPT = (
    "You extract concrete, real-world places from travel itineraries into JSON "
    "so they can be plotted on a map. Always respond with valid JSON."
)

STOPS_EXTRACTION_PROMPT = """
Extract the specific, named places mentioned in this itinerary in chronological day order as JSON.

Trip Request:
{user_query}

Itinerary:
{itinerary}

Return a JSON object with this exact shape:
{{
  "stops": [
    {{"day": 1, "city": "Paris", "name": "Louvre Museum", "category": "sight"}}
  ]
}}

Rules:
- Include only real, specific places that can be geocoded on a map (landmarks, museums, parks, neighborhoods, named restaurants/markets, named hotels, train stations/airports).
- Skip vague descriptions without a specific place name (e.g. "Dinner at a local restaurant", "Free time", "Check in to hotel").
- Set "city" to the specific city or town for that stop (important for multi-city trips).
- Keep at most 12 stops total (prioritizing top sights, hotels, and transit hubs), preserving day order.
- Set "category" to one of: sight, food, hotel, transit, activity, other.
"""


class ItineraryStop(BaseModel):
    day: int = Field(description="1-based day number in the trip.")
    city: str = Field(default="", description="Specific city or town for this stop.")
    name: str = Field(description="Specific named place suitable for map search.")
    category: str = Field(
        description="One of: sight, food, hotel, transit, activity, other."
    )


class ItineraryStops(BaseModel):
    stops: list[ItineraryStop] = Field(default_factory=list)


def _normalize_category(raw: str) -> str:
    value = (raw or "").strip().lower()
    if value in VALID_CATEGORIES:
        return value
    aliases = {
        "restaurant": "food",
        "cafe": "food",
        "dining": "food",
        "market": "food",
        "attraction": "sight",
        "landmark": "sight",
        "museum": "sight",
        "temple": "sight",
        "accommodation": "hotel",
        "lodging": "hotel",
        "airport": "transit",
        "station": "transit",
        "transport": "transit",
    }
    return aliases.get(value, "other")


def _parse_stops_fallback(llm, messages: list) -> ItineraryStops:
    """Plain completion fallback when Groq rejects json_mode/tool_use validation."""

    raw = llm.invoke(messages)
    text = getattr(raw, "content", "") or ""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return ItineraryStops()
    data = json.loads(match.group(0))
    return ItineraryStops.model_validate(data)


def extract_stops(itinerary: str, user_query: str = "") -> list[dict]:
    """Use Groq structured output (with plain JSON fallback) to extract stop dicts."""

    if not itinerary or not itinerary.strip():
        return []

    prompt = STOPS_EXTRACTION_PROMPT.format(
        user_query=user_query,
        itinerary=truncate(itinerary, 4500),
    )
    messages = [
        SystemMessage(content=STOPS_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    llm = get_llm()
    try:
        structured_llm = llm.with_structured_output(ItineraryStops, method="json_mode")
        parsed: ItineraryStops = structured_llm.invoke(messages)
    except Exception as error:
        logger.warning("Structured stop extraction fell back to plain JSON: %s", error)
        parsed = _parse_stops_fallback(llm, messages)

    seen: set[tuple[int, str]] = set()
    cleaned: list[dict] = []

    for stop in parsed.stops[:MAX_MAP_STOPS]:
        name = " ".join(stop.name.split())
        if not name:
            continue

        day = max(1, int(stop.day))
        dedupe_key = (day, name.lower())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        item = {
            "day": day,
            "name": name,
            "category": _normalize_category(stop.category),
        }
        city = " ".join((stop.city or "").split())
        if city:
            item["city"] = city
        cleaned.append(item)

    return cleaned


def order_day_stops_by_proximity(map_points: list[dict]) -> list[dict]:
    """
    Order stops within each day using nearest-neighbor haversine routing and
    annotate each stop with `leg_km` from the preceding stop on that day.
    """

    by_day: dict[int, list[dict]] = {}
    for pt in map_points:
        by_day.setdefault(int(pt.get("day", 1)), []).append(dict(pt))

    ordered: list[dict] = []
    for day in sorted(by_day):
        remaining = by_day[day]
        current = remaining.pop(0)
        current["leg_km"] = 0.0
        ordered.append(current)

        while remaining:
            nearest_idx = min(
                range(len(remaining)),
                key=lambda i: haversine_km(
                    current["lat"],
                    current["lng"],
                    remaining[i]["lat"],
                    remaining[i]["lng"],
                ),
            )
            nxt = remaining.pop(nearest_idx)
            nxt["leg_km"] = round(
                haversine_km(current["lat"], current["lng"], nxt["lat"], nxt["lng"]),
                2,
            )
            ordered.append(nxt)
            current = nxt

    return ordered


def geocode_stops(
    stops: list[dict],
    destination: Optional[str] = None,
    cache_only: bool = False,
) -> tuple[list[dict], list[dict]]:
    """
    Resolve stops to map points (`lat`/`lng`) and any remaining `pending_stops`.

    When `cache_only=True`, only Redis cache hits are attached immediately and
    cache misses are returned in `pending_stops` for lazy browser geocoding.
    """

    map_points: list[dict] = []
    pending_stops: list[dict] = []
    lookup = get_cached_place if cache_only else geocode_within_destination

    for stop in stops:
        bias_city = stop.get("city") or destination
        coords = lookup(stop["name"], destination=bias_city)
        if coords is None:
            if cache_only:
                pending = {
                    "day": stop["day"],
                    "name": stop["name"],
                    "category": stop["category"],
                }
                if bias_city:
                    pending["destination"] = bias_city
                pending_stops.append(pending)
            continue

        map_points.append(
            {
                "day": stop["day"],
                "name": stop["name"],
                "category": stop["category"],
                "lat": coords["lat"],
                "lng": coords["lng"],
                "display_name": coords["display_name"],
                "provider": coords["provider"],
            }
        )

    return order_day_stops_by_proximity(map_points), pending_stops


def _extract_destination(user_query: str) -> Optional[str]:
    from src.agents.destination import extract_destination

    return extract_destination(user_query)


def map_stops_node(state: TravelState) -> dict:
    """LangGraph node that extracts and geocodes stops from the generated itinerary."""

    started = time.perf_counter()
    itinerary = state.get("itinerary", "")
    user_query = state.get("user_query", "")

    if not itinerary or not itinerary.strip():
        return {
            "map_points": [],
            "pending_stops": [],
            "extracted_stops_count": 0,
            "timings_ms": {"map_ms": int((time.perf_counter() - started) * 1000)},
        }

    destination: Optional[str] = None
    try:
        destination = _extract_destination(user_query) if user_query else None
    except Exception as error:
        logger.warning("Destination extraction failed during stop mapping: %s", error)

    stops_count = 0
    pending_stops: list[dict] = []
    warnings: list[str] = []
    try:
        stops = extract_stops(itinerary, user_query=user_query)
        stops_count = len(stops)
        map_points, pending_stops = geocode_stops(
            stops,
            destination=destination,
            cache_only=settings.MAP_LAZY_GEOCODE,
        )
    except Exception as error:
        logger.warning("Stop extraction/geocoding failed: %s", error)
        warnings.append(f"Map stops step failed ({error}); displaying itinerary without map pins.")
        map_points = []
        pending_stops = []

    return {
        "map_points": map_points,
        "pending_stops": pending_stops,
        "extracted_stops_count": stops_count,
        "timings_ms": {"map_ms": int((time.perf_counter() - started) * 1000)},
        "warnings": warnings,
        "llm_calls": bump_llm_calls(state),
    }
