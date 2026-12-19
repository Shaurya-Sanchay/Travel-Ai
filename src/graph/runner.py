"""Entry point the API layer calls to run one travel planning request."""

import re
import uuid

from langchain_core.messages import HumanMessage

from src.config.session import require
from src.graph.graph import get_travel_graph
from src.graph.state import initial_state
from src.rl.bandit import record_auto_feedback

_NEW_TRIP_RE = re.compile(
    r"\b(?:plan\b.*\btrip\b|new trip|trip to|vacation in|holiday in|travel to|itinerary for)\b",
    re.IGNORECASE,
)


def is_followup_query(user_input: str, saved_state: dict) -> bool:
    """Return True when `user_input` continues an existing saved itinerary on the thread."""

    if not saved_state or not (saved_state.get("itinerary") or "").strip():
        return False

    text = (user_input or "").strip()
    if _NEW_TRIP_RE.search(text):
        return False

    return True


def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
    use_rag: bool = True,
) -> dict:
    # Check everything up front so the caller learns about every missing key
    # at once, rather than one per failed attempt.
    require("GROQ_API_KEY", "DATABASE_URL")

    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    graph = get_travel_graph()
    saved_state: dict = {}
    try:
        snapshot = graph.get_state(config)
        if snapshot and getattr(snapshot, "values", None):
            saved_state = dict(snapshot.values)
    except Exception:
        saved_state = {}

    followup = is_followup_query(user_input, saved_state)
    if followup:
        payload = {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "use_rag": use_rag,
            "is_followup": True,
            "timings_ms": {},
        }
    else:
        payload = initial_state(user_input, use_rag=use_rag)

    result = graph.invoke(payload, config=config)

    final_answer = result["messages"][-1].content
    map_points = result.get("map_points", [])
    pending_stops = result.get("pending_stops", [])
    guide_citations = result.get("guide_citations", [])
    timings_ms = result.get("timings_ms", {})

    rl_info = None
    decision_id = result.get("rl_decision_id") or ""
    arm_name = result.get("rl_arm") or ""
    features = result.get("rl_features") or []
    if decision_id and arm_name and features and not followup:
        extracted_count = result.get("extracted_stops_count", 0)
        resolved_or_pending = len(map_points) if not pending_stops else extracted_count
        auto_reward = record_auto_feedback(
            decision_id=decision_id,
            arm_name=arm_name,
            features=features,
            extracted_stops_count=extracted_count,
            geocoded_points_count=resolved_or_pending,
            citations_count=len(guide_citations),
            guide_ms=int(timings_ms.get("guide_ms", 0)),
        )
        rl_info = {
            "decision_id": decision_id,
            "arm": arm_name,
            "auto_reward": auto_reward,
        }

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "guide_citations": guide_citations,
        "itinerary": result.get("itinerary", ""),
        "map_points": map_points,
        "pending_stops": pending_stops,
        "timings_ms": timings_ms,
        "rl": rl_info,
        "is_followup": followup,
        "llm_calls": result.get("llm_calls", 0),
    }


if __name__ == "__main__":
    # Run with:  python -m src.graph.runner
    user_query = (
        "I want to plan a trip to Paris in July. "
        "Can you help me find flights, hotels, and an itinerary?"
    )

    output = run_travel_agent(user_query, thread_id="test_thread_001")
    print(output["answer"])
