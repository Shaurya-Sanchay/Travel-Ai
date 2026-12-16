"""Lightweight NumPy LinUCB contextual bandit for adaptive RAG+ retrieval."""

from src.rl.bandit import (
    FEATURE_NAMES,
    RETRIEVAL_ARMS,
    LinUCBBandit,
    compute_auto_reward,
    extract_context_features,
    get_bandit,
    record_auto_feedback,
    record_user_feedback,
)

__all__ = [
    "FEATURE_NAMES",
    "LinUCBBandit",
    "RETRIEVAL_ARMS",
    "compute_auto_reward",
    "extract_context_features",
    "get_bandit",
    "record_auto_feedback",
    "record_user_feedback",
]
