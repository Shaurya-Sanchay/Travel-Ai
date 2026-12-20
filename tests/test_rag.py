"""Unit tests for src/rag chunking, hybrid retrieval, citations, and graph wiring."""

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

from src.rag.build_kb import chunk_wikivoyage_text  # noqa: E402
from src.rag.guide_node import destination_guide_node  # noqa: E402
from src.rag.retriever import (  # noqa: E402
    KnowledgeBaseIndex,
    format_citations,
    retrieve_destination_guide,
)


SAMPLE_WIKIVOYAGE = """
== Understand ==
Paris is the capital of France, divided by the Seine into the Left and Right Banks.

== See ==
=== Landmarks ===
The Eiffel Tower and the Louvre Museum are iconic landmarks in central Paris.

== Eat ==
Try fresh croissants and bistro classics in Le Marais and Saint-Germain-des-Pres.

== Go next ==
Take a day trip to Versailles or Chartres by regional train.
"""


def test_chunk_wikivoyage_text_parses_sections_and_skips_go_next():
    chunks = chunk_wikivoyage_text(
        "Paris",
        SAMPLE_WIKIVOYAGE,
        "https://en.wikivoyage.org/wiki/Paris",
    )

    assert len(chunks) == 3
    categories = [c["category"] for c in chunks]
    assert categories == ["overview", "sights", "food"]
    assert chunks[1]["section"] == "See > Landmarks"
    assert all(c["source"] == "wikivoyage" for c in chunks)


def test_kb_index_hybrid_search_filters_and_reranks():
    chunks = [
        {
            "id": 0,
            "city": "Paris",
            "section": "See",
            "category": "sights",
            "text": "Louvre Museum houses the Mona Lisa in central Paris.",
            "source": "wikivoyage",
            "url": "https://en.wikivoyage.org/wiki/Paris",
        },
        {
            "id": 1,
            "city": "Paris",
            "section": "Eat",
            "category": "food",
            "text": "Rue Cler and Le Marais offer bakeries, cheese shops, and bistros.",
            "source": "wikivoyage",
            "url": "https://en.wikivoyage.org/wiki/Paris",
        },
        {
            "id": 2,
            "city": "Tokyo",
            "section": "Eat",
            "category": "food",
            "text": "Tsukiji Outer Market is famous for sushi and street food.",
            "source": "wikivoyage",
            "url": "https://en.wikivoyage.org/wiki/Tokyo",
        },
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.2, 0.98, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    index = KnowledgeBaseIndex(chunks=chunks, embeddings=embeddings)

    # City filter prevents Tokyo from matching a Paris food query
    res = index.search(
        query="bakeries and bistros",
        city="Paris",
        categories=["food"],
        top_k=3,
        embed_fn=lambda _: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        rerank_fn=lambda _, hits: (hits, False),
    )
    assert res["in_kb"] is True
    assert len(res["results"]) == 1
    assert res["results"][0]["city"] == "Paris"
    assert res["results"][0]["category"] == "food"

    # Missing city returns in_kb=False so Tavily fallback can activate
    miss = index.search(
        query="beaches",
        city="Reykjavik",
        embed_fn=lambda _: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        rerank_fn=lambda _, hits: (hits, False),
    )
    assert miss["in_kb"] is False
    assert miss["results"] == []


def test_retrieve_destination_guide_falls_back_to_tavily_when_kb_missing():
    rewrite_out = {
        "month": "April",
        "budget": "mid-range",
        "interests": ["food"],
        "categories": ["food"],
        "search_query": "Reykjavik April mid-range food guide",
        "llm_calls": 1,
    }
    fallback_hits = [
        {
            "city": "Reykjavik",
            "section": "Web Travel Guide",
            "category": "overview",
            "text": "Visit Hallgrimskirkja and sample lamb soup downtown.",
            "source": "tavily",
            "url": "",
            "score": 1.0,
        }
    ]

    with patch("src.rag.retriever.rewrite_guide_query", return_value=rewrite_out), patch(
        "src.rag.retriever.get_kb_index", return_value=None
    ), patch("src.rag.retriever._tavily_fallback", return_value=fallback_hits):
        out = retrieve_destination_guide("Plan Reykjavik in April", destination="Reykjavik")

    assert out["used_fallback"] is True
    assert "[1] (Tavily Web Guide: Reykjavik)" in out["snippets_text"]
    assert len(out["citations"]) == 1
    assert out["llm_calls_used"] == 1


def test_retrieve_uses_dense_confidence_fallback_without_reranker():
    chunks = [
        {
            "id": 0,
            "city": "Bangkok",
            "section": "Eat",
            "category": "food",
            "text": "Pad thai and mango sticky rice stalls along Sukhumvit.",
            "source": "wikivoyage",
            "url": "https://en.wikivoyage.org/wiki/Bangkok",
        }
    ]
    embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
    index = KnowledgeBaseIndex(chunks=chunks, embeddings=embeddings)

    rewrite_out = {
        "month": "",
        "budget": "",
        "interests": ["skiing"],
        "categories": ["activities"],
        "search_query": "Bangkok alpine ski resorts",
        "llm_calls": 1,
    }
    tavily_hits = [
        {
            "city": "Bangkok",
            "section": "Web Travel Guide",
            "category": "overview",
            "text": "No alpine ski resorts exist in tropical Bangkok.",
            "source": "tavily",
            "url": "",
            "score": 1.0,
        }
    ]

    with patch("src.rag.retriever.settings.RAG_ENABLE_RERANKER", False), patch(
        "src.rag.retriever.settings.RAG_MIN_DENSE_CONFIDENCE", 0.62
    ), patch("src.rag.retriever.settings.RAG_ENABLE_TAVILY_FALLBACK", True), patch(
        "src.rag.retriever.rewrite_guide_query", return_value=rewrite_out
    ), patch("src.rag.retriever.get_kb_index", return_value=index), patch(
        "src.rag.retriever._embed_query",
        return_value=np.array([0.35, 0.9367], dtype=np.float32),
    ), patch("src.rag.retriever._tavily_fallback", return_value=tavily_hits):
        out = retrieve_destination_guide("ski resorts in Bangkok", destination="Bangkok")

    assert out["reranked"] is False
    assert out["used_fallback"] is True
    assert any(c["source"] == "tavily" for c in out["citations"])


def test_ondemand_wikivoyage_indexes_missing_city():
    chunks = [
        {
            "id": 0,
            "city": "Paris",
            "section": "See",
            "category": "sights",
            "text": "Louvre Museum in Paris.",
            "source": "wikivoyage",
            "url": "https://en.wikivoyage.org/wiki/Paris",
        }
    ]
    main_index = KnowledgeBaseIndex(chunks=chunks, embeddings=np.array([[1.0, 0.0]], dtype=np.float32))

    ondemand_chunks = [
        {
            "id": 0,
            "city": "Edinburgh",
            "section": "See",
            "category": "sights",
            "text": "Edinburgh Castle dominates the Royal Mile skyline.",
            "source": "wikivoyage",
            "url": "https://en.wikivoyage.org/wiki/Edinburgh",
        }
    ]
    ondemand_idx = KnowledgeBaseIndex(
        chunks=ondemand_chunks,
        embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
    )

    rewrite_out = {
        "month": "",
        "budget": "",
        "interests": ["castle"],
        "categories": ["sights"],
        "search_query": "Edinburgh castle Royal Mile",
        "llm_calls": 1,
    }
    with patch("src.rag.retriever.settings.RAG_ENABLE_RERANKER", False), patch(
        "src.rag.retriever.settings.RAG_MIN_DENSE_CONFIDENCE", 0.5
    ), patch("src.rag.retriever.rewrite_guide_query", return_value=rewrite_out), patch(
        "src.rag.retriever.get_kb_index", return_value=main_index
    ), patch("src.rag.retriever._get_ondemand_city_index", return_value=ondemand_idx), patch(
        "src.rag.retriever._embed_query", return_value=np.array([1.0, 0.0], dtype=np.float32)
    ):
        out = retrieve_destination_guide("Plan Edinburgh castle walk", destination="Edinburgh")

    assert out["used_fallback"] is False
    assert any("Edinburgh Castle" in c["label"] or c["city"] == "Edinburgh" for c in out["citations"])


def test_destination_guide_node_respects_use_rag_toggle():
    disabled = destination_guide_node({"user_query": "Paris", "use_rag": False})
    assert disabled["guide_context"] == ""
    assert disabled["guide_citations"] == []

    fake_rag = {
        "snippets_text": "[1] (Wikivoyage: Paris > See) Louvre Museum.",
        "citations": [{"id": 1, "label": "Wikivoyage: Paris > See"}],
        "llm_calls_used": 1,
    }
    with patch("src.rag.guide_node._extract_destination", return_value="Paris"), patch(
        "src.rag.guide_node.retrieve_destination_guide", return_value=fake_rag
    ):
        enabled = destination_guide_node(
            {"user_query": "Paris trip", "use_rag": True, "llm_calls": 2}
        )

    assert enabled["guide_context"] == fake_rag["snippets_text"]
    assert enabled["guide_citations"] == fake_rag["citations"]
    assert enabled["llm_calls"] == 1


def test_format_citations_and_graph_wiring():
    text, cites = format_citations(
        [
            {
                "city": "Kyoto",
                "section": "See",
                "category": "sights",
                "text": "Fushimi Inari Shrine has thousands of torii gates.",
                "source": "wikivoyage",
                "url": "https://en.wikivoyage.org/wiki/Kyoto",
                "score": 0.92,
            }
        ]
    )
    assert "[1] (Wikivoyage: Kyoto > See)" in text
    assert cites[0]["url"] == "https://en.wikivoyage.org/wiki/Kyoto"

    from src.graph.graph import build_graph
    from src.graph.state import initial_state

    state = initial_state("Kyoto in April", use_rag=False)
    assert state["use_rag"] is False
    assert state["guide_context"] == ""
    assert state["guide_citations"] == []

    graph = build_graph()
    assert "destination_guide" in graph.nodes
    assert ("prepare_research", "destination_guide") in graph.edges
    assert ("destination_guide", "itinerary_agent") in graph.edges
