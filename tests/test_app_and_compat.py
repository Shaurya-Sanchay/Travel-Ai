"""Tests for old-checkpoint compatibility, /api/geocode rate limiting, and UI/config hardening."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module  # noqa: E402
from src.agents.final_agent import final_agent  # noqa: E402
from src.agents.itinerary_agent import itinerary_agent  # noqa: E402
from src.eval.evaluate import DEFAULT_RETRIEVAL_EVAL_SET  # noqa: E402
from src.geo.stops import map_stops_node  # noqa: E402
from src.graph.state import _merge_timings  # noqa: E402
from src.rag.guide_node import destination_guide_node  # noqa: E402
from src.rag.retriever import _rerank_hits  # noqa: E402


def test_old_checkpoint_without_new_fields_does_not_crash():
    """Simulate resuming a state saved before guide_context/map_points/timings_ms existed."""

    legacy_state = {
        "messages": [],
        "user_query": "3 days in Paris",
        "flight_results": "CDG flights available",
        "hotel_results": "Hotel in Le Marais",
        "weather_results": "Sunny 22C",
        "itinerary": "",
        "llm_calls": 2,
    }

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = SimpleNamespace(content="Day 1: Louvre Museum [1].")

    fake_rag = {
        "snippets_text": "[1] (Wikivoyage: Paris > See) Louvre Museum.",
        "citations": [{"id": 1, "label": "Wikivoyage: Paris > See"}],
        "llm_calls_used": 1,
    }

    with patch("src.rag.guide_node._extract_destination", return_value="Paris"), patch(
        "src.rag.guide_node.retrieve_destination_guide", return_value=fake_rag
    ):
        g_out = destination_guide_node(legacy_state)

    merged = {**legacy_state, **g_out}
    assert merged["guide_context"] == fake_rag["snippets_text"]
    assert "guide_ms" in merged["timings_ms"]

    with patch("src.agents.itinerary_agent.get_llm", return_value=fake_llm):
        i_out = itinerary_agent(merged)
    merged.update(i_out)

    with patch("src.geo.stops.settings.MAP_LAZY_GEOCODE", False), patch(
        "src.geo.stops._extract_destination", return_value="Paris"
    ), patch(
        "src.geo.stops.extract_stops",
        return_value=[{"day": 1, "name": "Louvre Museum", "category": "sight"}],
    ), patch(
        "src.geo.stops.geocode_within_destination",
        return_value={"lat": 48.8606, "lng": 2.3376, "display_name": "Louvre", "provider": "nominatim"},
    ):
        m_out = map_stops_node(merged)

    merged["map_points"] = m_out["map_points"]
    merged["timings_ms"] = _merge_timings(merged.get("timings_ms"), m_out["timings_ms"])
    assert len(merged["map_points"]) == 1
    assert "guide_ms" in merged["timings_ms"]
    assert "map_ms" in merged["timings_ms"]

    with patch("src.agents.final_agent.get_llm", return_value=fake_llm):
        f_out = final_agent(merged)
    assert f_out["messages"][0].content


def test_api_geocode_and_rate_limit():
    app_module._geocode_requests.clear()
    client = TestClient(app_module.app)

    bad = client.get("/api/geocode?q=")
    assert bad.status_code == 400

    hit_payload = {
        "lat": 48.8584,
        "lng": 2.2945,
        "display_name": "Eiffel Tower, Paris",
        "provider": "nominatim",
    }

    with patch.object(app_module.settings, "GEOCODE_RATE_LIMIT_REQUESTS", 2), patch(
        "app.geocode_within_destination", return_value=hit_payload
    ):
        r1 = client.get("/api/geocode?q=Eiffel%20Tower&destination=Paris", headers={"x-forwarded-for": "1.1.1.1"})
        r2 = client.get("/api/geocode?q=Louvre&destination=Paris", headers={"x-forwarded-for": "1.1.1.1"})
        r3 = client.get("/api/geocode?q=Notre%20Dame&destination=Paris", headers={"x-forwarded-for": "1.1.1.1"})
        # Separate client IP behind proxy gets its own bucket
        r4 = client.get("/api/geocode?q=Notre%20Dame&destination=Paris", headers={"x-forwarded-for": "2.2.2.2"})

    assert r1.status_code == 200
    assert r1.json()["result"] == hit_payload
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    assert r4.status_code == 200


def test_home_html_contains_leaflet_and_attributions():
    client = TestClient(app_module.app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "Wikivoyage" in html
    assert "CC BY-SA 4.0" in html
    assert "OpenStreetMap" in html
    assert "/static/js/map.js" in html


def test_reranker_env_toggle_skips_cross_encoder():
    hits = [{"city": "Paris", "section": "See", "text": "Louvre", "score": 0.5}]
    with patch("src.rag.retriever.settings.RAG_ENABLE_RERANKER", False), patch(
        "src.rag.retriever._get_reranker"
    ) as mock_reranker:
        out_hits, reranked = _rerank_hits("Louvre", hits, "Xenova/ms-marco-MiniLM-L-6-v2")

    assert reranked is False
    assert out_hits == hits
    mock_reranker.assert_not_called()


def test_eval_set_has_40_plus_diverse_questions():
    assert len(DEFAULT_RETRIEVAL_EVAL_SET) >= 70
    negatives = [item for item in DEFAULT_RETRIEVAL_EVAL_SET if item["kind"] == "negative"]
    assert len(negatives) >= 30


def test_feedback_endpoint_is_rate_limited():
    app_module._feedback_requests.clear()
    client = TestClient(app_module.app)
    with patch.object(app_module.settings, "FEEDBACK_RATE_LIMIT_REQUESTS", 2), patch(
        "app.record_user_feedback",
        return_value={"already_rated": False, "decision_id": "d1", "arm": "hybrid_balanced", "rating": 1},
    ):
        assert client.post("/api/feedback", json={"decision_id": "d1", "rating": 1}).status_code == 200
        assert client.post("/api/feedback", json={"decision_id": "d2", "rating": 1}).status_code == 200
        limited = client.post("/api/feedback", json={"decision_id": "d3", "rating": 1})

    assert limited.status_code == 429
    app_module._feedback_requests.clear()


def test_followup_detection_and_graph_routing():
    from src.graph.graph import route_entry
    from src.graph.runner import is_followup_query

    saved = {"user_query": "4 days in Paris", "itinerary": "Day 1: Louvre"}
    assert is_followup_query("Make Day 2 cheaper", saved) is True
    assert is_followup_query("now plan Rome", saved) is False
    assert is_followup_query("Plan a 5 day trip to Tokyo", saved) is False
    assert is_followup_query("Make Day 2 cheaper", {}) is False

    assert route_entry({"is_followup": False, "itinerary": "", "user_query": "Paris"}) == "full_pipeline"
    assert (
        route_entry({"is_followup": True, "itinerary": "Day 1: Louvre", "user_query": "Make Day 2 cheaper"})
        == "followup_itinerary"
    )
    assert (
        route_entry({"is_followup": True, "itinerary": "Day 1: Louvre", "user_query": "What currency do they use?"})
        == "followup_qa"
    )


def test_travel_stream_and_input_limit_and_429_message():
    client = TestClient(app_module.app)

    too_long = "x" * (app_module.settings.MAX_USER_MESSAGE_CHARS + 5)
    assert client.post("/api/travel", json={"message": too_long}).status_code == 400

    with patch("app.run_travel_agent", side_effect=RuntimeError("Error code: 429 rate_limit_exceeded")):
        r429 = client.post("/api/travel", json={"message": "3 days in Paris"})
    assert r429.status_code == 429
    assert "rate limit" in r429.json()["error"].lower()

    fake_events = [
        ("meta", {"thread_id": "t_stream", "is_followup": False}),
        ("node", {"node": "flight_agent"}),
        ("result", {"thread_id": "t_stream", "answer": "Plan ok", "llm_calls": 3}),
    ]
    with patch("app.stream_travel_agent", return_value=iter(fake_events)):
        resp = client.post("/api/travel/stream", json={"message": "3 days in Paris"})
    assert resp.status_code == 200
    assert '"type": "node"' in resp.text
    assert '"type": "result"' in resp.text
    assert '"type": "error"' not in resp.text


def test_monitor_endpoint_exposes_rag_calibration_and_geo_metrics():
    client = TestClient(app_module.app)
    resp = client.get("/api/monitor")
    assert resp.status_code == 200
    data = resp.json()
    assert data["rag"]["config"]["dense_threshold"] == app_module.settings.RAG_MIN_DENSE_CONFIDENCE
    assert "counters" in data["rag"]
    assert "radius_rejections" in data["geo"]
    assert data["eval_baseline"]["hybrid_rrf"]["test_neg_rejected_rate"] == 1.0


def test_weather_open_meteo_fallback_without_key(monkeypatch):
    from src.mcp_servers import weather_server

    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)

    geo_resp = SimpleNamespace(
        status_code=200,
        json=lambda: {"results": [{"name": "Patna", "latitude": 25.59, "longitude": 85.13}]},
    )
    wx_resp = SimpleNamespace(
        status_code=200,
        json=lambda: {
            "current": {
                "temperature_2m": 21.5,
                "apparent_temperature": 21.0,
                "relative_humidity_2m": 60,
                "weather_code": 2,
                "wind_speed_10m": 4.2,
            },
            "hourly": {
                "time": ["2026-12-23T06:00", "2026-12-23T07:00", "2026-12-23T08:00", "2026-12-23T09:00"],
                "temperature_2m": [18.0, 19.0, 20.0, 22.0],
                "weather_code": [1, 1, 2, 2],
            },
        },
    )

    with patch("src.mcp_servers.weather_server.requests.get", side_effect=[geo_resp, wx_resp, geo_resp, wx_resp]):
        cur = weather_server.get_current_weather("Patna")
        fc = weather_server.get_forecast("Patna")

    assert cur["source"] == "open-meteo"
    assert cur["city"] == "Patna"
    assert cur["condition"] == "partly cloudy"
    assert fc["source"] == "open-meteo"
    assert len(fc["forecast"]) == 2


def test_travel_stream_emits_keepalive_on_queue_empty():
    import queue as std_queue

    class KeepaliveOnceQueue(std_queue.Queue):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._raised = False

        def get(self, block=True, timeout=None):
            if not self._raised:
                self._raised = True
                raise std_queue.Empty
            return super().get(block=block, timeout=timeout)

    fake_events = [
        ("node", {"node": "weather_agent"}),
        ("result", {"thread_id": "t_keepalive", "answer": "Plan ok", "llm_calls": 1}),
    ]
    client = TestClient(app_module.app)
    with (
        patch.object(app_module.queue, "Queue", KeepaliveOnceQueue),
        patch("app.stream_travel_agent", return_value=iter(fake_events)),
    ):
        resp = client.post("/api/travel/stream", json={"message": "2 days in Patna"})

    assert resp.status_code == 200
    assert ": keepalive" in resp.text
    assert '"type": "result"' in resp.text


def test_decoupled_pipeline_continues_with_warnings_when_steps_fail():
    from langgraph.checkpoint.memory import InMemorySaver

    from src.graph.graph import build_graph
    from src.graph.runner import run_travel_agent, stream_travel_agent

    failing_llm = MagicMock()
    failing_llm.invoke.side_effect = RuntimeError("429 upstream quota exhausted")
    failing_llm.with_structured_output.side_effect = RuntimeError("schema unavailable")

    compiled = build_graph().compile(checkpointer=InMemorySaver())

    with (
        patch("src.graph.runner.require"),
        patch("src.graph.runner.get_travel_graph", return_value=compiled),
        patch("src.agents.flight_agent.aviation_mcp_call", side_effect=RuntimeError("aviation down")),
        patch("src.agents.hotel_agent.tavily_mcp_search", side_effect=RuntimeError("tavily timeout")),
        patch("src.agents.weather_agent._fetch_weather_and_forecast", side_effect=RuntimeError("weather down")),
        patch("src.agents.destination.get_llm", return_value=failing_llm),
        patch("src.rag.guide_node._extract_destination", return_value="Patna"),
        patch("src.rag.guide_node.get_kb_index", return_value=None),
        patch("src.rag.guide_node.retrieve_destination_guide", side_effect=RuntimeError("rag down")),
        patch("src.geo.stops._extract_destination", return_value="Patna"),
        patch("src.agents.flight_agent.get_llm", return_value=failing_llm),
        patch("src.agents.itinerary_agent.get_llm", return_value=failing_llm),
        patch("src.geo.stops.get_llm", return_value=failing_llm),
        patch("src.agents.final_agent.get_llm", return_value=failing_llm),
        patch("src.rl.bandit._get_db_connection", return_value=None),
    ):
        res = run_travel_agent("Plan 2 days to Patna from Gaya", thread_id="decoupled_1")
        assert res["answer"]
        assert len(res["warnings"]) >= 5
        assert any("Flights" in w for w in res["warnings"])
        assert any("Hotels" in w for w in res["warnings"])
        assert any("Weather" in w for w in res["warnings"])
        assert any("Destination guide" in w for w in res["warnings"])
        assert any("Itinerary" in w for w in res["warnings"])

        events = list(stream_travel_agent("Plan 2 days to Patna from Gaya", thread_id="decoupled_2"))
        node_events = [p for kind, p in events if kind == "node"]
        assert len(node_events) == 7
        assert all("warnings" in p for p in node_events)
        assert any(p["warnings"] for p in node_events)
