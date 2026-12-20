"""
Lightweight NumPy LinUCB contextual bandit for adaptive RAG+ retrieval.

Why LinUCB here:
- Pure NumPy (~kilobytes of state, zero PyTorch/GPU overhead, <1 ms per call).
- Learns which retrieval strategy (balanced hybrid, semantic-heavy, keyword-heavy,
  or KB + live Tavily) performs best for each type of trip query.
- Persists state and decision history in PostgreSQL when available, falling back
  cleanly to in-memory state if no DB is configured.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import threading
import uuid
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalArm:
    name: str
    bm25_weight: float
    dense_weight: float
    top_k: int
    force_tavily: bool


RETRIEVAL_ARMS: tuple[RetrievalArm, ...] = (
    RetrievalArm(
        name="hybrid_balanced",
        bm25_weight=1.0,
        dense_weight=1.0,
        top_k=5,
        force_tavily=False,
    ),
    RetrievalArm(
        name="semantic_deep",
        bm25_weight=0.6,
        dense_weight=1.4,
        top_k=7,
        force_tavily=False,
    ),
    RetrievalArm(
        name="keyword_focused",
        bm25_weight=1.5,
        dense_weight=0.7,
        top_k=5,
        force_tavily=False,
    ),
    RetrievalArm(
        name="hybrid_plus_web",
        bm25_weight=1.0,
        dense_weight=1.0,
        top_k=4,
        force_tavily=True,
    ),
)

ARM_BY_NAME: dict[str, RetrievalArm] = {arm.name: arm for arm in RETRIEVAL_ARMS}

FEATURE_NAMES = (
    "bias",
    "in_kb",
    "multi_city",
    "has_categories",
    "query_len_norm",
    "has_budget_or_season",
)

_SEASON_BUDGET_RE = re.compile(
    r"(\$\d+|\bbudget\b|\bmid-range\b|\bbackpacker\b|\bluxury\b|"
    r"\bjanuary\b|\bfebruary\b|\bmarch\b|\bapril\b|\bmay\b|\bjune\b|"
    r"\bjuly\b|\baugust\b|\bseptember\b|\boctober\b|\bnovember\b|\bdecember\b|"
    r"\bspring\b|\bsummer\b|\bautumn\b|\bfall\b|\bwinter\b)",
    re.IGNORECASE,
)


def extract_context_features(
    user_query: str,
    destination: Optional[str],
    in_kb: bool,
    categories: Optional[list[str]] = None,
) -> list[float]:
    """Build a 6-dim numeric context vector using zero LLM calls."""

    q = (user_query or "").strip()
    dest = (destination or "").strip()
    multi_city = 1.0 if ("," in dest or " and " in dest.lower()) else 0.0
    has_cats = 1.0 if categories else 0.0
    len_norm = min(1.0, len(q.split()) / 30.0)
    has_ctx = 1.0 if _SEASON_BUDGET_RE.search(q) else 0.0

    return [
        1.0,
        1.0 if in_kb else 0.0,
        multi_city,
        has_cats,
        round(len_norm, 4),
        has_ctx,
    ]


def compute_auto_reward(
    extracted_stops_count: int,
    geocoded_points_count: int,
    citations_count: int,
    guide_ms: int,
) -> float:
    """
    Intrinsic reward in [0.0, 1.0] combining geocode grounding, citation presence,
    and retrieval latency.
    """

    if extracted_stops_count > 0:
        grounding_ratio = min(1.0, geocoded_points_count / extracted_stops_count)
    else:
        grounding_ratio = 0.25

    citation_bonus = 0.15 if citations_count > 0 else 0.0
    latency_penalty = min(0.25, max(0, guide_ms) / 20000.0)

    raw = 0.85 * grounding_ratio + citation_bonus - latency_penalty
    return round(max(0.0, min(1.0, raw)), 4)


class LinUCBBandit:
    """Disjoint LinUCB contextual bandit backed by small NumPy matrices."""

    def __init__(self, alpha: float = 0.5, dim: int = len(FEATURE_NAMES)):
        self.alpha = float(alpha)
        self.dim = int(dim)
        self._lock = threading.Lock()
        self._A: dict[str, np.ndarray] = {
            arm.name: np.eye(self.dim, dtype=np.float64) for arm in RETRIEVAL_ARMS
        }
        self._b: dict[str, np.ndarray] = {
            arm.name: np.zeros(self.dim, dtype=np.float64) for arm in RETRIEVAL_ARMS
        }
        self._pulls: dict[str, int] = {arm.name: 0 for arm in RETRIEVAL_ARMS}
        self._reward_sum: dict[str, float] = {arm.name: 0.0 for arm in RETRIEVAL_ARMS}

    def select_arm(self, features: list[float]) -> tuple[RetrievalArm, dict[str, float]]:
        """Pick the arm maximizing UCB score for `features`."""

        x = np.asarray(features, dtype=np.float64)
        scores: dict[str, float] = {}

        with self._lock:
            for arm in RETRIEVAL_ARMS:
                A_inv = np.linalg.inv(self._A[arm.name])
                theta = A_inv @ self._b[arm.name]
                exploit = float(theta @ x)
                explore = self.alpha * float(np.sqrt(max(0.0, float(x @ A_inv @ x))))
                scores[arm.name] = round(exploit + explore, 6)

        best_name = max(scores, key=lambda name: scores[name])
        return ARM_BY_NAME[best_name], scores

    def update(self, arm_name: str, features: list[float], reward: float, count_pull: bool = True) -> None:
        if arm_name not in ARM_BY_NAME:
            raise ValueError(f"Unknown arm: {arm_name}")

        x = np.asarray(features, dtype=np.float64)
        r = float(reward)

        with self._lock:
            self._A[arm_name] = self._A[arm_name] + np.outer(x, x)
            self._b[arm_name] = self._b[arm_name] + r * x
            if count_pull:
                self._pulls[arm_name] += 1
            self._reward_sum[arm_name] += r

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "alpha": self.alpha,
                "dim": self.dim,
                "arms": {
                    arm.name: {
                        "A": self._A[arm.name].tolist(),
                        "b": self._b[arm.name].tolist(),
                        "pulls": self._pulls[arm.name],
                        "reward_sum": round(self._reward_sum[arm.name], 6),
                    }
                    for arm in RETRIEVAL_ARMS
                },
            }

    def load_dict(self, data: dict) -> None:
        arms = data.get("arms") or {}
        with self._lock:
            for arm in RETRIEVAL_ARMS:
                entry = arms.get(arm.name)
                if not entry:
                    continue
                A = np.asarray(entry["A"], dtype=np.float64)
                b = np.asarray(entry["b"], dtype=np.float64)
                if A.shape == (self.dim, self.dim) and b.shape == (self.dim,):
                    self._A[arm.name] = A
                    self._b[arm.name] = b
                    self._pulls[arm.name] = int(entry.get("pulls", 0))
                    self._reward_sum[arm.name] = float(entry.get("reward_sum", 0.0))

    def stats(self) -> dict:
        with self._lock:
            arm_stats = {}
            total_pulls = 0
            for arm in RETRIEVAL_ARMS:
                pulls = self._pulls[arm.name]
                total_pulls += pulls
                r_sum = self._reward_sum[arm.name]
                arm_stats[arm.name] = {
                    "pulls": pulls,
                    "mean_reward": round(r_sum / pulls, 4) if pulls else 0.0,
                    "config": {
                        "bm25_weight": arm.bm25_weight,
                        "dense_weight": arm.dense_weight,
                        "top_k": arm.top_k,
                        "force_tavily": arm.force_tavily,
                    },
                }
            return {
                "algorithm": "LinUCB",
                "alpha": self.alpha,
                "features": list(FEATURE_NAMES),
                "total_pulls": total_pulls,
                "arms": arm_stats,
            }


# =========================
# Persistence & Decision Log
# =========================

_bandit_lock = threading.Lock()
_bandit: Optional[LinUCBBandit] = None
_bandit_loaded_from_db = False

# In-memory fallback decision store (capped to avoid unbounded growth)
_MAX_DECISIONS = 500
_decisions: dict[str, dict] = {}


def _get_db_connection():
    """
    Always persist contextual bandit state to the server's configured DATABASE_URL,
    never to a caller-supplied per-session DATABASE_URL.
    """

    from src.clients.checkpointer import get_connection
    from src.config import settings

    db_url = (settings.DATABASE_URL or "").strip()
    if not db_url:
        return None
    return get_connection(settings.normalize_database_url(db_url))


def _ensure_tables(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rl_bandit_state (
                id INTEGER PRIMARY KEY,
                state_json JSONB NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rl_decisions (
                decision_id TEXT PRIMARY KEY,
                arm_name TEXT NOT NULL,
                features_json JSONB NOT NULL,
                auto_reward DOUBLE PRECISION,
                user_rating INTEGER,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )


def _load_bandit_from_db(bandit: LinUCBBandit) -> bool:
    try:
        conn = _get_db_connection()
        if conn is None:
            return False
        _ensure_tables(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT state_json FROM rl_bandit_state WHERE id = 1")
            row = cur.fetchone()
        if row and row.get("state_json"):
            payload = row["state_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            bandit.load_dict(payload)
        return True
    except Exception as error:
        logger.debug("RL DB load skipped (%s); using in-memory state.", error)
        return False


def _save_bandit_to_db(bandit: LinUCBBandit) -> None:
    try:
        conn = _get_db_connection()
        if conn is None:
            return
        _ensure_tables(conn)
        payload = json.dumps(bandit.to_dict())
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rl_bandit_state (id, state_json, updated_at)
                VALUES (1, %s::jsonb, NOW())
                ON CONFLICT (id) DO UPDATE
                SET state_json = EXCLUDED.state_json, updated_at = NOW();
                """,
                (payload,),
            )
    except Exception as error:
        logger.debug("RL DB save skipped (%s).", error)


def get_bandit() -> LinUCBBandit:
    """Return the singleton LinUCB bandit, loading persisted weights once if available."""

    global _bandit, _bandit_loaded_from_db

    with _bandit_lock:
        if _bandit is None:
            from src.config import settings

            _bandit = LinUCBBandit(alpha=settings.RL_ALPHA)
        if not _bandit_loaded_from_db:
            _bandit_loaded_from_db = _load_bandit_from_db(_bandit)
        return _bandit


def new_decision_id() -> str:
    return f"rl_{uuid.uuid4().hex[:16]}"


def _store_decision(decision_id: str, arm_name: str, features: list[float], auto_reward: float) -> None:
    with _bandit_lock:
        if len(_decisions) >= _MAX_DECISIONS:
            oldest_key = next(iter(_decisions))
            _decisions.pop(oldest_key, None)
        _decisions[decision_id] = {
            "arm_name": arm_name,
            "features": features,
            "auto_reward": auto_reward,
            "user_rating": None,
        }

    try:
        conn = _get_db_connection()
        if conn is None:
            return
        _ensure_tables(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rl_decisions (decision_id, arm_name, features_json, auto_reward)
                VALUES (%s, %s, %s::jsonb, %s)
                ON CONFLICT (decision_id) DO NOTHING;
                """,
                (decision_id, arm_name, json.dumps(features), auto_reward),
            )
    except Exception as error:
        logger.debug("RL decision DB insert skipped (%s).", error)


def _fetch_decision(decision_id: str) -> Optional[dict]:
    with _bandit_lock:
        if decision_id in _decisions:
            return dict(_decisions[decision_id])

    try:
        conn = _get_db_connection()
        if conn is None:
            return None
        _ensure_tables(conn)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT arm_name, features_json, auto_reward, user_rating "
                "FROM rl_decisions WHERE decision_id = %s",
                (decision_id,),
            )
            row = cur.fetchone()
        if not row:
            return None
        feats = row["features_json"]
        if isinstance(feats, str):
            feats = json.loads(feats)
        return {
            "arm_name": row["arm_name"],
            "features": feats,
            "auto_reward": row["auto_reward"],
            "user_rating": row["user_rating"],
        }
    except Exception as error:
        logger.debug("RL decision DB fetch skipped (%s).", error)
        return None


def _mark_user_rating(decision_id: str, rating: int) -> None:
    with _bandit_lock:
        if decision_id in _decisions:
            _decisions[decision_id]["user_rating"] = rating

    try:
        conn = _get_db_connection()
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE rl_decisions SET user_rating = %s WHERE decision_id = %s",
                (rating, decision_id),
            )
    except Exception as error:
        logger.debug("RL rating DB update skipped (%s).", error)


def record_auto_feedback(
    decision_id: str,
    arm_name: str,
    features: list[float],
    extracted_stops_count: int,
    geocoded_points_count: int,
    citations_count: int,
    guide_ms: int,
) -> float:
    """Compute automatic grounding/latency reward and update the LinUCB policy."""

    reward = compute_auto_reward(
        extracted_stops_count=extracted_stops_count,
        geocoded_points_count=geocoded_points_count,
        citations_count=citations_count,
        guide_ms=guide_ms,
    )

    bandit = get_bandit()
    # Half weight for intrinsic auto-reward so explicit user feedback can refine it.
    bandit.update(arm_name, features, reward * 0.5, count_pull=True)
    _store_decision(decision_id, arm_name, features, reward)
    _save_bandit_to_db(bandit)
    return reward


def record_user_feedback(decision_id: str, rating: int) -> dict:
    """
    Apply explicit user 👍 (+1) / 👎 (-1) feedback once per decision_id.
    """

    if rating not in (1, -1):
        raise ValueError("Rating must be 1 (thumbs up) or -1 (thumbs down).")

    decision = _fetch_decision(decision_id)
    if decision is None:
        raise KeyError(f"Unknown decision_id: {decision_id}")

    if decision.get("user_rating") is not None:
        return {
            "already_rated": True,
            "decision_id": decision_id,
            "arm": decision["arm_name"],
            "rating": decision["user_rating"],
        }

    # +0.5 for thumbs-up, -0.5 for thumbs-down (paired with initial 0.5*auto_reward).
    user_delta = 0.5 if rating == 1 else -0.5
    bandit = get_bandit()
    bandit.update(decision["arm_name"], decision["features"], user_delta, count_pull=False)
    _mark_user_rating(decision_id, rating)
    _save_bandit_to_db(bandit)

    return {
        "already_rated": False,
        "decision_id": decision_id,
        "arm": decision["arm_name"],
        "rating": rating,
    }
