"""Unit tests for src/eval Hit@K retrieval and geocode grounding evaluation."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_optional_stubs() -> None:
    """Stub heavy runtime deps only when running outside the project venv."""

    if "rank_bm25" not in sys.modules and importlib.util.find_spec("rank_bm25") is None:
        bm25_mod = types.ModuleType("rank_bm25")

        class _SimpleBM25:
            def __init__(self, corpus):
                self.corpus = [set(doc) for doc in corpus]

            def get_scores(self, query_tokens):
                q = set(query_tokens)
                return np.array([float(len(q & doc)) for doc in self.corpus], dtype=float)

        bm25_mod.BM25Okapi = _SimpleBM25
        sys.modules["rank_bm25"] = bm25_mod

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

            def add_node(self, name, fn):
                self.nodes[name] = fn

            def add_edge(self, src, dst):
                self.edges.append((src, dst))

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

from src.eval.evaluate import (  # noqa: E402
    benchmark_confidence_sweep,
    benchmark_linucb_bandit,
    benchmark_retrieval_ablation,
    compare_rag_vs_no_rag,
    compute_geocode_grounding,
    evaluate_retrieval_hit_at_k,
    haversine_km,
)
from src.rag.retriever import KnowledgeBaseIndex  # noqa: E402


def test_haversine_km():
    paris_to_louvre = haversine_km(48.8566, 2.3522, 48.8606, 2.3376)
    assert 0.5 < paris_to_louvre < 3.0

    paris_to_tokyo = haversine_km(48.8566, 2.3522, 35.6762, 139.6503)
    assert 9500 < paris_to_tokyo < 9900


def test_evaluate_retrieval_hit_at_k():
    chunks = [
        {
            "id": 0,
            "city": "Paris",
            "section": "See",
            "category": "sights",
            "text": "The Louvre Museum displays the Mona Lisa.",
        },
        {
            "id": 1,
            "city": "Tokyo",
            "section": "Eat",
            "category": "food",
            "text": "Tsukiji Outer Market is famous for fresh sushi.",
        },
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    index = KnowledgeBaseIndex(chunks=chunks, embeddings=embeddings)

    eval_set = [
        {
            "city": "Paris",
            "query": "famous art museum",
            "categories": ["sights"],
            "expected_terms": ["louvre"],
        },
        {
            "city": "Paris",
            "query": "beaches",
            "categories": ["sights"],
            "expected_terms": ["bondi"],
        },
    ]

    report = evaluate_retrieval_hit_at_k(
        index,
        eval_set=eval_set,
        k=2,
        embed_fn=lambda _: np.array([1.0, 0.0], dtype=np.float32),
        rerank_fn=lambda _, hits: (hits, False),
    )

    assert report["in_kb_n"] == 2
    assert report["total_n"] == 2
    assert report["hit_at_k"] == 0.5
    assert report["mrr_at_k"] == 0.5


def test_compute_geocode_grounding_checks_destination_bounds():
    fake_stops = [
        {"day": 1, "name": "Louvre Museum", "category": "sight"},
        {"day": 1, "name": "Fake Hallucinated Cafe", "category": "food"},
        {"day": 2, "name": "Far Away City Landmark", "category": "sight"},
    ]

    def fake_geocode(name, destination=None):
        if name == "Paris":
            return {"lat": 48.8566, "lng": 2.3522, "display_name": "Paris", "provider": "nominatim"}
        if name == "Louvre Museum":
            return {"lat": 48.8606, "lng": 2.3376, "display_name": "Louvre", "provider": "nominatim"}
        if name == "Far Away City Landmark":
            return {"lat": 35.6762, "lng": 139.6503, "display_name": "Tokyo", "provider": "nominatim"}
        return None

    with patch("src.eval.evaluate.extract_stops", return_value=fake_stops), patch(
        "src.eval.evaluate.geocode_place", side_effect=fake_geocode
    ):
        report = compute_geocode_grounding("Day 1 itinerary", "Paris")

    assert report["total_stops"] == 3
    assert report["grounded_stops"] == 1
    assert report["grounding_rate"] == 0.3333


def test_compare_rag_vs_no_rag():
    def fake_run(query, thread_id=None, use_rag=True):
        return {"itinerary": "grounded" if use_rag else "ungrounded"}

    def fake_grounding(itinerary, destination, max_distance_km=150.0):
        if itinerary == "grounded":
            return {"total_stops": 4, "grounded_stops": 4, "grounding_rate": 1.0, "details": []}
        return {"total_stops": 4, "grounded_stops": 2, "grounding_rate": 0.5, "details": []}

    with patch("src.graph.runner.run_travel_agent", side_effect=fake_run), patch(
        "src.eval.evaluate.compute_geocode_grounding", side_effect=fake_grounding
    ):
        report = compare_rag_vs_no_rag(
            [{"destination": "Paris", "query": "4 days in Paris"}],
            pause_seconds=0,
        )

    assert report["rag_on"]["grounding_rate"] == 1.0
    assert report["rag_off"]["grounding_rate"] == 0.5
    assert report["delta_grounding_rate"] == 0.5


def test_benchmark_ablation_sweep_and_linucb_simulation():
    chunks = [
        {"id": 0, "city": "Paris", "section": "See", "category": "sights", "text": "The Louvre Museum displays the Mona Lisa."},
        {"id": 1, "city": "Paris", "section": "Eat", "category": "food", "text": "Le Marais bakeries and bistros."},
        {"id": 2, "city": "Paris", "section": "Transit", "category": "transit", "text": "Metro and RER trains from CDG."},
        {"id": 3, "city": "Paris", "section": "Sleep", "category": "hotels", "text": "Boutique hotels in Saint-Germain."},
    ]
    embeddings = np.array(
        [[1.0, 0.0], [0.2, 0.98], [0.1, 0.99], [0.0, 1.0]],
        dtype=np.float32,
    )
    index = KnowledgeBaseIndex(chunks=chunks, embeddings=embeddings)
    eval_set = [
        {"kind": "in_kb", "city": "Paris", "query": "art museum", "categories": ["sights"], "expected_terms": ["louvre"]},
        {"kind": "out_of_kb", "city": "Santorini", "query": "caldera", "categories": ["sights"], "expected_terms": []},
        {"kind": "negative", "city": "Paris", "query": "ski slopes", "categories": ["activities"], "expected_terms": []},
    ]

    ablation = benchmark_retrieval_ablation(
        index,
        eval_set=eval_set,
        k=3,
        embed_fn=lambda _: np.array([1.0, 0.0], dtype=np.float32),
        include_reranker=False,
    )
    assert set(ablation["modes"]) == {"bm25_only", "vector_only", "hybrid_rrf"}
    assert ablation["modes"]["hybrid_rrf"]["hit_at_k"] == 1.0

    sweep = benchmark_confidence_sweep(
        [
            {"kind": "in_kb", "confidence": -2.0},
            {"kind": "negative", "confidence": -11.0},
        ],
        thresholds=(-12.0, -9.5, 0.0),
    )
    assert sweep[1] == {"threshold": -9.5, "in_kb_kept_rate": 1.0, "negative_rejected_rate": 1.0}

    sim = benchmark_linucb_bandit(rounds=120, seed=7)
    assert sim["linucb"]["mean_reward"] > sim["fixed_hybrid_balanced"]["mean_reward"]
    assert sim["linucb"]["cumulative_regret"] < sim["random"]["cumulative_regret"]
