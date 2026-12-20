"""Unit tests for the lightweight NumPy LinUCB bandit and RL API endpoints."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module  # noqa: E402
from src.rag.guide_node import destination_guide_node  # noqa: E402
from src.rag.retriever import KnowledgeBaseIndex  # noqa: E402
from src.rl import bandit as bandit_mod  # noqa: E402
from src.rl.bandit import (  # noqa: E402
    LinUCBBandit,
    compute_auto_reward,
    extract_context_features,
    record_auto_feedback,
)


def test_extract_context_features_and_auto_reward():
    feats = extract_context_features(
        "Plan a 6 day trip to Amsterdam, Berlin and Prague in April with a $1500 budget",
        destination="Amsterdam, Berlin, Prague",
        in_kb=True,
        categories=["sights", "food"],
    )
    assert len(feats) == 6
    assert feats[0] == 1.0  # bias
    assert feats[1] == 1.0  # in_kb
    assert feats[2] == 1.0  # multi_city
    assert feats[3] == 1.0  # has_categories
    assert feats[5] == 1.0  # has_budget_or_season

    high = compute_auto_reward(10, 10, 5, 1000)
    low = compute_auto_reward(10, 2, 0, 20000)
    assert 0.8 < high <= 1.0
    assert 0.0 <= low < 0.3


def test_linucb_bandit_learns_preferred_arm_and_roundtrips():
    bandit = LinUCBBandit(alpha=0.2)
    ctx_in_kb = [1.0, 1.0, 0.0, 1.0, 0.4, 1.0]

    for _ in range(8):
        bandit.update("semantic_deep", ctx_in_kb, reward=1.0)
        bandit.update("keyword_focused", ctx_in_kb, reward=0.1)
        bandit.update("hybrid_balanced", ctx_in_kb, reward=0.2)
        bandit.update("hybrid_plus_web", ctx_in_kb, reward=0.1)

    chosen, _ = bandit.select_arm(ctx_in_kb)
    assert chosen.name == "semantic_deep"

    restored = LinUCBBandit(alpha=0.2)
    restored.load_dict(bandit.to_dict())
    chosen_after, _ = restored.select_arm(ctx_in_kb)
    assert chosen_after.name == "semantic_deep"
    assert restored.stats()["total_pulls"] == 32


def test_weighted_rrf_changes_ranking():
    chunks = [
        {"id": 0, "city": "Paris", "section": "See", "category": "sights", "text": "Louvre Museum art gallery"},
        {"id": 1, "city": "Paris", "section": "Eat", "category": "food", "text": "Fresh croissants and bistros"},
        {"id": 2, "city": "Paris", "section": "See", "category": "sights", "text": "Eiffel Tower iron lattice monument"},
        {"id": 3, "city": "Paris", "section": "Transit", "category": "transit", "text": "Metro and RER commuter trains"},
    ]
    embeddings = np.array(
        [[0.1, 0.99], [0.99, 0.1], [0.2, 0.98], [0.3, 0.95]],
        dtype=np.float32,
    )
    idx = KnowledgeBaseIndex(chunks=chunks, embeddings=embeddings)

    # Keyword favors chunk 0 ("Louvre"), vector favors chunk 1 ([1, 0])
    kw_res = idx.search(
        query="Louvre",
        city="Paris",
        bm25_weight=3.0,
        dense_weight=0.1,
        embed_fn=lambda _: np.array([1.0, 0.0], dtype=np.float32),
        rerank_fn=lambda _, hits: (hits, False),
    )
    assert kw_res["results"][0]["id"] == 0

    vec_res = idx.search(
        query="Louvre",
        city="Paris",
        bm25_weight=0.1,
        dense_weight=3.0,
        embed_fn=lambda _: np.array([1.0, 0.0], dtype=np.float32),
        rerank_fn=lambda _, hits: (hits, False),
    )
    assert vec_res["results"][0]["id"] == 1


def test_destination_guide_node_records_rl_arm_and_feedback_api():
    bandit_mod._decisions.clear()
    fresh = LinUCBBandit(alpha=0.5)

    fake_rag = {
        "snippets_text": "[1] (Wikivoyage: Paris > See) Louvre Museum.",
        "citations": [{"id": 1, "label": "Wikivoyage: Paris > See"}],
        "llm_calls_used": 1,
    }

    with patch("src.rag.guide_node._extract_destination", return_value="Paris"), patch(
        "src.rag.guide_node.get_kb_index", return_value=None
    ), patch("src.rag.guide_node.get_bandit", return_value=fresh), patch(
        "src.rag.guide_node.retrieve_destination_guide", return_value=fake_rag
    ):
        node_out = destination_guide_node({"user_query": "Paris trip in July", "use_rag": True, "llm_calls": 1})

    assert node_out["rl_decision_id"].startswith("rl_")
    assert node_out["rl_arm"] in {a.name for a in bandit_mod.RETRIEVAL_ARMS}
    assert len(node_out["rl_features"]) == 6

    with patch("src.rl.bandit._get_db_connection", return_value=None), patch(
        "src.rl.bandit.get_bandit", return_value=fresh
    ), patch("app.get_bandit", return_value=fresh):
        reward = record_auto_feedback(
            decision_id=node_out["rl_decision_id"],
            arm_name=node_out["rl_arm"],
            features=node_out["rl_features"],
            extracted_stops_count=10,
            geocoded_points_count=10,
            citations_count=1,
            guide_ms=1200,
        )
        assert reward > 0.9

        client = TestClient(app_module.app)
        bad = client.post("/api/feedback", json={"decision_id": node_out["rl_decision_id"], "rating": 5})
        assert bad.status_code == 400

        miss = client.post("/api/feedback", json={"decision_id": "rl_missing", "rating": 1})
        assert miss.status_code == 404

        ok = client.post("/api/feedback", json={"decision_id": node_out["rl_decision_id"], "rating": 1})
        assert ok.status_code == 200
        assert ok.json()["already_rated"] is False

        dup = client.post("/api/feedback", json={"decision_id": node_out["rl_decision_id"], "rating": -1})
        assert dup.status_code == 200
        assert dup.json()["already_rated"] is True

        stats = client.get("/api/rl/stats")
        assert stats.status_code == 200
        assert stats.json()["total_pulls"] == 1


def test_bandit_db_ignores_user_session_database_url():
    from src.config import settings
    from src.config.session import use_credentials

    with patch.object(settings, "DATABASE_URL", "postgresql://server:pw@db:5432/serverdb"), patch(
        "src.clients.checkpointer.get_connection", return_value="SERVER_CONN"
    ) as mock_conn, use_credentials({"database_url": "postgresql://attacker:pw@evil/userdb"}):
        conn = bandit_mod._get_db_connection()

    assert conn == "SERVER_CONN"
    mock_conn.assert_called_once()
    assert "serverdb" in mock_conn.call_args[0][0]
    assert "evil" not in mock_conn.call_args[0][0]
