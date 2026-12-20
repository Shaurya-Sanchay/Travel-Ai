"""Unit tests for src/geo geocoding and itinerary stop extraction."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_optional_stubs() -> None:
    """Stub heavy runtime deps only when running outside the project venv."""

    if "redis" not in sys.modules and importlib.util.find_spec("redis") is None:
        redis_mod = types.ModuleType("redis")

        class _ConnErr(Exception):
            pass

        class _TimeoutErr(Exception):
            pass

        class _FakeRedis:
            @classmethod
            def from_url(cls, *args, **kwargs):
                raise _ConnErr("stubbed redis")

        redis_mod.ConnectionError = _ConnErr
        redis_mod.TimeoutError = _TimeoutErr
        redis_mod.Redis = _FakeRedis
        sys.modules["redis"] = redis_mod

    if "langchain_core" not in sys.modules and importlib.util.find_spec("langchain_core") is None:
        lc_core = types.ModuleType("langchain_core")
        lc_messages = types.ModuleType("langchain_core.messages")

        class _Msg:
            def __init__(self, content=""):
                self.content = content

        lc_messages.AnyMessage = _Msg
        lc_messages.HumanMessage = _Msg
        lc_messages.SystemMessage = _Msg
        lc_messages.AIMessage = _Msg
        sys.modules["langchain_core"] = lc_core
        sys.modules["langchain_core.messages"] = lc_messages

    if "langchain_groq" not in sys.modules and importlib.util.find_spec("langchain_groq") is None:
        lc_groq = types.ModuleType("langchain_groq")

        class _FakeChatGroq:
            def __init__(self, *args, **kwargs):
                pass

        lc_groq.ChatGroq = _FakeChatGroq
        sys.modules["langchain_groq"] = lc_groq

    if "psycopg" not in sys.modules and importlib.util.find_spec("psycopg") is None:
        psycopg_mod = types.ModuleType("psycopg")
        psycopg_rows = types.ModuleType("psycopg.rows")
        psycopg_mod.Connection = object
        psycopg_rows.dict_row = object()
        sys.modules["psycopg"] = psycopg_mod
        sys.modules["psycopg.rows"] = psycopg_rows

    if "langgraph" not in sys.modules and importlib.util.find_spec("langgraph") is None:
        lg_mod = types.ModuleType("langgraph")
        lg_ckpt = types.ModuleType("langgraph.checkpoint")
        lg_pg = types.ModuleType("langgraph.checkpoint.postgres")
        lg_graph = types.ModuleType("langgraph.graph")

        class _FakePostgresSaver:
            def __init__(self, *args, **kwargs):
                pass

            def setup(self):
                pass

        class _FakeStateGraph:
            def __init__(self, state_cls):
                self.state_cls = state_cls
                self.nodes = {}
                self.edges = []
                self.conditional_edges = []

            def add_node(self, name, fn):
                self.nodes[name] = fn

            def add_edge(self, src, dst):
                self.edges.append((src, dst))

            def add_conditional_edges(self, src, path, mapping):
                self.conditional_edges.append((src, path, mapping))

        lg_pg.PostgresSaver = _FakePostgresSaver
        lg_graph.START = "__start__"
        lg_graph.END = "__end__"
        lg_graph.StateGraph = _FakeStateGraph
        sys.modules["langgraph"] = lg_mod
        sys.modules["langgraph.checkpoint"] = lg_ckpt
        sys.modules["langgraph.checkpoint.postgres"] = lg_pg
        sys.modules["langgraph.graph"] = lg_graph

    if (
        "langchain_mcp_adapters" not in sys.modules
        and importlib.util.find_spec("langchain_mcp_adapters") is None
    ):
        mcp_adapt = types.ModuleType("langchain_mcp_adapters")
        mcp_client = types.ModuleType("langchain_mcp_adapters.client")

        class _FakeMultiServerMCPClient:
            def __init__(self, *args, **kwargs):
                pass

        mcp_client.MultiServerMCPClient = _FakeMultiServerMCPClient
        sys.modules["langchain_mcp_adapters"] = mcp_adapt
        sys.modules["langchain_mcp_adapters.client"] = mcp_client


_ensure_optional_stubs()

import requests  # noqa: E402
import pytest  # noqa: E402
from src.geo.geocode import _build_query, geocode_place, geocode_within_destination  # noqa: E402
from src.geo.stops import (  # noqa: E402
    ItineraryStop,
    ItineraryStops,
    extract_stops,
    geocode_stops,
    map_stops_node,
    order_day_stops_by_proximity,
)


@pytest.fixture(autouse=True)
def _bypass_redis_cache():
    """Keep unit tests independent of any local Redis cache state."""

    with patch("src.clients.cache.get_client", return_value=None):
        yield


def test_build_query_biases_with_destination():
    assert _build_query("Louvre Museum", "Paris") == "Louvre Museum, Paris"
    assert _build_query("Eiffel Tower, Paris", "Paris") == "Eiffel Tower, Paris"
    assert _build_query("  Tokyo   Tower ", None) == "Tokyo Tower"


def test_geocode_place_nominatim_hit():
    fake_resp = MagicMock()
    fake_resp.json.return_value = [
        {"lat": "48.8583701", "lon": "2.2944813", "display_name": "Eiffel Tower, Paris, France"}
    ]
    fake_resp.raise_for_status.return_value = None

    with patch("src.geo.geocode._throttle_nominatim"), patch(
        "src.geo.geocode.requests.get", return_value=fake_resp
    ) as mock_get:
        result = geocode_place("Eiffel Tower", destination="Paris")

    assert result == {
        "lat": 48.8583701,
        "lng": 2.2944813,
        "display_name": "Eiffel Tower, Paris, France",
        "provider": "nominatim",
    }
    assert mock_get.call_count == 1


def test_geocode_place_falls_back_to_photon():
    nominatim_empty = MagicMock()
    nominatim_empty.json.return_value = []
    nominatim_empty.raise_for_status.return_value = None

    photon_hit = MagicMock()
    photon_hit.json.return_value = {
        "features": [
            {
                "geometry": {"coordinates": [139.7454, 35.6586]},
                "properties": {"name": "Tokyo Tower", "city": "Tokyo", "country": "Japan"},
            }
        ]
    }
    photon_hit.raise_for_status.return_value = None

    with patch("src.geo.geocode._throttle_nominatim"), patch(
        "src.geo.geocode.requests.get", side_effect=[nominatim_empty, photon_hit]
    ):
        result = geocode_place("Tokyo Tower", destination="Tokyo")

    assert result == {
        "lat": 35.6586,
        "lng": 139.7454,
        "display_name": "Tokyo Tower, Tokyo, Japan",
        "provider": "photon",
    }


def test_geocode_place_falls_back_to_arcgis():
    empty_list = MagicMock()
    empty_list.json.return_value = []
    empty_list.raise_for_status.return_value = None

    empty_photon = MagicMock()
    empty_photon.json.return_value = {"features": []}
    empty_photon.raise_for_status.return_value = None

    arcgis_hit = MagicMock()
    arcgis_hit.json.return_value = {
        "candidates": [
            {"address": "Colosseum, Rome", "location": {"x": 12.4922, "y": 41.8902}}
        ]
    }
    arcgis_hit.raise_for_status.return_value = None

    with patch("src.geo.geocode._throttle_nominatim"), patch(
        "src.geo.geocode.requests.get", side_effect=[empty_list, empty_photon, arcgis_hit]
    ):
        result = geocode_place("Colosseum", destination="Rome")

    assert result == {
        "lat": 41.8902,
        "lng": 12.4922,
        "display_name": "Colosseum, Rome",
        "provider": "arcgis",
    }


def test_geocode_place_returns_none_on_network_failure():
    with patch("src.geo.geocode._throttle_nominatim"), patch(
        "src.geo.geocode.requests.get", side_effect=requests.Timeout("timed out")
    ):
        assert geocode_place("Colosseum", destination="Rome") is None


def test_extract_stops_deduplicates_and_normalizes():
    fake_parsed = ItineraryStops(
        stops=[
            ItineraryStop(day=1, name="  Senso-ji Temple ", category="temple"),
            ItineraryStop(day=1, name="Senso-ji Temple", category="sight"),
            ItineraryStop(day=2, name="Tsukiji Outer Market", category="market"),
            ItineraryStop(day=0, name="Park Hyatt Tokyo", category="lodging"),
        ]
    )

    fake_structured = MagicMock()
    fake_structured.invoke.return_value = fake_parsed
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with patch("src.geo.stops.get_llm", return_value=fake_llm):
        stops = extract_stops("Day 1: Visit Senso-ji Temple...", user_query="Tokyo trip")

    assert stops == [
        {"day": 1, "name": "Senso-ji Temple", "category": "sight"},
        {"day": 2, "name": "Tsukiji Outer Market", "category": "food"},
        {"day": 1, "name": "Park Hyatt Tokyo", "category": "hotel"},
    ]


def test_map_stops_node_populates_map_points_and_bumps_llm_calls():
    fake_stops = [
        {"day": 1, "name": "Louvre Museum", "category": "sight"},
        {"day": 2, "name": "Imaginary Place", "category": "other"},
    ]

    def fake_geocode(name, destination=None):
        if name == "Louvre Museum":
            return {
                "lat": 48.8606,
                "lng": 2.3376,
                "display_name": "Louvre Museum, Paris",
                "provider": "nominatim",
            }
        return None

    state = {
        "user_query": "3 days in Paris",
        "itinerary": "Day 1: Louvre Museum",
        "llm_calls": 3,
    }

    with patch("src.geo.stops.settings.MAP_LAZY_GEOCODE", False), patch(
        "src.geo.stops._extract_destination", return_value="Paris"
    ), patch("src.geo.stops.extract_stops", return_value=fake_stops), patch(
        "src.geo.stops.geocode_within_destination", side_effect=fake_geocode
    ):
        update = map_stops_node(state)

    assert update["llm_calls"] == 1
    assert "messages" not in update
    assert update["pending_stops"] == []
    assert update["map_points"] == [
        {
            "day": 1,
            "name": "Louvre Museum",
            "category": "sight",
            "lat": 48.8606,
            "lng": 2.3376,
            "display_name": "Louvre Museum, Paris",
            "provider": "nominatim",
            "leg_km": 0.0,
        }
    ]


def test_geocode_within_destination_rejects_far_outlier_and_orders_route():
    def fake_cached(query):
        if query == "Kathmandu":
            return {"lat": 27.7172, "lng": 85.3240, "display_name": "Kathmandu", "provider": "nominatim"}
        if "Wrong Continent" in query:
            return {"lat": 40.7128, "lng": -74.0060, "display_name": "New York", "provider": "photon"}
        return {"lat": 27.7149, "lng": 85.2903, "display_name": "Swayambhunath, Kathmandu", "provider": "nominatim"}

    with patch("src.geo.geocode._geocode_query_cached", side_effect=fake_cached):
        rejected = geocode_within_destination("Wrong Continent", destination="Kathmandu", max_radius_km=50.0)
        accepted = geocode_within_destination("Swayambhunath", destination="Kathmandu", max_radius_km=50.0)

    assert rejected is None
    assert accepted is not None and accepted["display_name"].startswith("Swayambhunath")

    ordered = order_day_stops_by_proximity([
        {"day": 1, "name": "Start", "lat": 27.7172, "lng": 85.3240},
        {"day": 1, "name": "Far", "lat": 27.7500, "lng": 85.3600},
        {"day": 1, "name": "Near", "lat": 27.7180, "lng": 85.3250},
    ])
    assert [s["name"] for s in ordered] == ["Start", "Near", "Far"]
    assert ordered[1]["leg_km"] < ordered[2]["leg_km"]


def test_map_stops_node_lazy_mode_defers_uncached_stops():
    fake_stops = [
        {"day": 1, "name": "Louvre Museum", "category": "sight"},
        {"day": 2, "name": "Eiffel Tower", "category": "sight"},
    ]
    cached_louvre = {
        "lat": 48.8606,
        "lng": 2.3376,
        "display_name": "Louvre Museum, Paris",
        "provider": "nominatim",
    }

    def fake_cache_lookup(name, destination=None):
        return cached_louvre if name == "Louvre Museum" else None

    state = {"user_query": "2 days in Paris", "itinerary": "Day 1: Louvre", "llm_calls": 1}
    with patch("src.geo.stops.settings.MAP_LAZY_GEOCODE", True), patch(
        "src.geo.stops._extract_destination", return_value="Paris"
    ), patch("src.geo.stops.extract_stops", return_value=fake_stops), patch(
        "src.geo.stops.get_cached_place", side_effect=fake_cache_lookup
    ), patch("src.geo.stops.geocode_within_destination") as mock_http_geo:
        update = map_stops_node(state)

    mock_http_geo.assert_not_called()
    assert len(update["map_points"]) == 1
    assert update["map_points"][0]["name"] == "Louvre Museum"
    assert update["pending_stops"] == [
        {"day": 2, "name": "Eiffel Tower", "category": "sight", "destination": "Paris"}
    ]


def test_geocode_stops_skips_unmatched():
    stops = [{"day": 1, "name": "Nowhere", "category": "other"}]
    with patch("src.geo.stops.geocode_within_destination", return_value=None):
        points, pending = geocode_stops(stops, destination="Paris", cache_only=False)
    assert points == []
    assert pending == []


def test_extract_stops_falls_back_to_plain_json_on_groq_validation_error():
    fake_llm = MagicMock()
    fake_structured = MagicMock()
    fake_structured.invoke.side_effect = RuntimeError("json_validate_failed")
    fake_llm.with_structured_output.return_value = fake_structured
    fake_llm.invoke.return_value = MagicMock(
        content='Here is the JSON:\n```json\n{"stops": [{"day": 1, "city": "Rome", "name": "Colosseum", "category": "sight"}]}\n```'
    )

    with patch("src.geo.stops.get_llm", return_value=fake_llm):
        stops = extract_stops("Day 1: Colosseum", user_query="Rome")

    assert stops == [{"day": 1, "name": "Colosseum", "category": "sight", "city": "Rome"}]


def test_graph_wires_map_stops_after_itinerary():
    from src.graph.graph import build_graph
    from src.graph.state import initial_state

    state = initial_state("3 days in Paris")
    assert state["map_points"] == []

    graph = build_graph()
    assert "map_stops" in graph.nodes
    assert ("itinerary_agent", "map_stops") in graph.edges
    assert ("map_stops", "final_agent") in graph.edges

