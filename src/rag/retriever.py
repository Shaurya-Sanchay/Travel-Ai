"""Hybrid BM25 + ONNX vector retriever with reranking, query rewriting, and Tavily fallback."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.clients.llm import get_llm
from src.config import settings
from src.config.settings import (
    RAG_EMBED_MODEL,
    RAG_INDEX_DIR,
    RAG_RERANK_CANDIDATES,
    RAG_RERANK_MODEL,
    RAG_TOP_K,
)
from src.utils.async_utils import run_async, sanitize_untrusted_text

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RRF_K = 60

VALID_KB_CATEGORIES = {
    "sights",
    "activities",
    "food",
    "hotels",
    "transit",
    "shopping",
    "safety",
    "overview",
}


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class GuideQueryContext(BaseModel):
    month: str = Field(default="", description="Travel month or season if mentioned.")
    budget: str = Field(default="", description="Budget tier or amount if mentioned.")
    interests: list[str] = Field(
        default_factory=list,
        description="Traveller interests (e.g. food, temples, museums, nightlife).",
    )
    categories: list[str] = Field(
        default_factory=list,
        description="Relevant guide categories from: sights, activities, food, hotels, transit, shopping, safety, overview.",
    )
    search_query: str = Field(
        description="Focused search query combining destination, season, budget, and interests."
    )


_REWRITE_SYSTEM = (
    "You rewrite travel requests into focused destination-guide search queries "
    "with trip context and relevant guide categories. Always respond with valid JSON."
)

_REWRITE_PROMPT = """
Extract trip context and rewrite this request into a focused destination guide search query as JSON.

Destination: {destination}
User Request: {user_query}

Return a JSON object with keys: "month" (string), "budget" (string), "interests" (list of strings), "categories" (list from: sights, activities, food, hotels, transit, shopping, safety, overview), and "search_query" (string).
"""


def rewrite_guide_query(
    user_query: str,
    destination: Optional[str] = None,
) -> dict:
    """Rewrite a user trip query with month, budget, interests, and categories."""

    fallback = {
        "month": "",
        "budget": "",
        "interests": [],
        "categories": [],
        "search_query": f"{destination} {user_query}".strip() if destination else user_query,
        "llm_calls": 0,
    }

    if not user_query or not user_query.strip():
        return fallback

    try:
        structured = get_llm().with_structured_output(GuideQueryContext, method="json_mode")
        parsed: GuideQueryContext = structured.invoke([
            SystemMessage(content=_REWRITE_SYSTEM),
            HumanMessage(
                content=_REWRITE_PROMPT.format(
                    destination=destination or "unspecified",
                    user_query=user_query,
                )
            ),
        ])
        categories = [
            c.strip().lower()
            for c in parsed.categories
            if c and c.strip().lower() in VALID_KB_CATEGORIES
        ]
        search_query = " ".join((parsed.search_query or "").split()) or fallback["search_query"]
        return {
            "month": (parsed.month or "").strip(),
            "budget": (parsed.budget or "").strip(),
            "interests": [i.strip() for i in parsed.interests if i and i.strip()],
            "categories": categories,
            "search_query": search_query,
            "llm_calls": 1,
        }
    except Exception as error:
        logger.warning("Query rewrite failed; using raw query: %s", error)
        return fallback


@lru_cache(maxsize=2)
def _get_embedder(model_name: str):
    from fastembed import TextEmbedding

    # threads=1 prevents ONNXRuntime from allocating multi-hundred-MB per-thread arenas.
    return TextEmbedding(model_name=model_name, threads=1)


@lru_cache(maxsize=2)
def _get_reranker(model_name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name)


def _embed_query(query: str, model_name: str) -> Optional[np.ndarray]:
    try:
        embedder = _get_embedder(model_name)
        vec = np.asarray(list(embedder.embed([query]))[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec
    except Exception as error:
        logger.warning("Query embedding unavailable (%s); using BM25 only.", error)
        return None


def _rerank_hits(
    query: str,
    hits: list[dict],
    model_name: str,
) -> tuple[list[dict], bool]:
    if not hits or not settings.RAG_ENABLE_RERANKER:
        return hits, False

    try:
        reranker = _get_reranker(model_name)
        docs = [f"{h['city']} {h['section']}: {h['text']}" for h in hits]
        scores = [float(s) for s in reranker.rerank(query, docs)]
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = score
            hit["score"] = score
        hits.sort(key=lambda h: h["rerank_score"], reverse=True)
        return hits, True
    except Exception as error:
        logger.warning("Cross-encoder reranker unavailable (%s); keeping RRF order.", error)
        return hits, False


class KnowledgeBaseIndex:
    """In-memory BM25 + NumPy cosine index loaded from kb/index/."""

    def __init__(
        self,
        chunks: list[dict],
        embeddings: np.ndarray,
        embed_model: str = RAG_EMBED_MODEL,
        rerank_model: str = RAG_RERANK_MODEL,
    ):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.embeddings = embeddings
        self.embed_model = embed_model
        self.rerank_model = rerank_model

        corpus_tokens = [
            tokenize(f"{c.get('city', '')} {c.get('section', '')} {c.get('text', '')}")
            for c in chunks
        ]
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
        self._city_lookup: dict[str, str] = {}
        for chunk in chunks:
            city = chunk.get("city", "")
            if city:
                self._city_lookup[city.lower()] = city

    @classmethod
    def load(cls, index_dir: Path = RAG_INDEX_DIR) -> Optional["KnowledgeBaseIndex"]:
        chunks_path = index_dir / "chunks.jsonl"
        embeddings_path = index_dir / "embeddings.npy"
        manifest_path = index_dir / "manifest.json"

        if not chunks_path.exists() or not embeddings_path.exists():
            return None

        chunks: list[dict] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))

        if not chunks:
            return None

        embeddings = np.load(embeddings_path).astype(np.float32)
        embed_model = RAG_EMBED_MODEL
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                embed_model = manifest.get("embed_model") or embed_model
            except Exception:
                pass

        return cls(chunks=chunks, embeddings=embeddings, embed_model=embed_model)

    def _match_city(self, city: Optional[str]) -> Optional[str]:
        if not city or not city.strip():
            return None

        target = city.strip().lower()
        if target in self._city_lookup:
            return self._city_lookup[target]

        for known_lower, canonical in self._city_lookup.items():
            if target in known_lower or known_lower in target:
                return canonical

        return None

    def search(
        self,
        query: str,
        city: Optional[str] = None,
        categories: Optional[list[str]] = None,
        top_k: int = RAG_TOP_K,
        candidate_k: int = RAG_RERANK_CANDIDATES,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        embed_fn: Any = None,
        rerank_fn: Any = None,
    ) -> dict:
        """Hybrid BM25 + dense vector search with RRF fusion and optional reranking."""

        if not self.chunks or self.bm25 is None:
            return {"results": [], "confidence": 0.0, "in_kb": False, "reranked": False}

        matched_city: Optional[str] = None
        if city and city.strip():
            matched_city = self._match_city(city)
            if matched_city is None:
                return {"results": [], "confidence": 0.0, "in_kb": False, "reranked": False}

        candidate_indices = [
            idx
            for idx, chunk in enumerate(self.chunks)
            if matched_city is None or chunk.get("city") == matched_city
        ]

        if categories:
            cat_set = {c.lower() for c in categories}
            filtered = [
                idx
                for idx in candidate_indices
                if (self.chunks[idx].get("category") or "").lower() in cat_set
            ]
            if filtered:
                candidate_indices = filtered

        if not candidate_indices:
            return {"results": [], "confidence": 0.0, "in_kb": False, "reranked": False}

        # Sparse (BM25) ranking over candidate indices
        q_tokens = tokenize(query)
        bm25_all = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))
        bm25_ranked = sorted(
            candidate_indices,
            key=lambda idx: float(bm25_all[idx]),
            reverse=True,
        )

        # Dense (cosine) ranking over candidate indices
        query_vec = None
        if float(dense_weight) > 0:
            query_vec = (
                embed_fn(query)
                if embed_fn is not None
                else _embed_query(query, self.embed_model)
            )
        dense_ranked: list[int] = []
        dense_scores_map: dict[int, float] = {}
        if query_vec is not None and len(self.embeddings) == len(self.chunks):
            sub_matrix = self.embeddings[candidate_indices]
            raw_sims = sub_matrix @ query_vec
            for pos, idx in enumerate(candidate_indices):
                dense_scores_map[idx] = float(raw_sims[pos])
            dense_ranked = sorted(
                candidate_indices,
                key=lambda idx: dense_scores_map[idx],
                reverse=True,
            )

        # Reciprocal Rank Fusion (weighted by RL bandit arm)
        rrf_scores: dict[int, float] = {idx: 0.0 for idx in candidate_indices}
        for rank, idx in enumerate(bm25_ranked[: max(candidate_k * 2, 30)], start=1):
            if float(bm25_all[idx]) > 0:
                rrf_scores[idx] += float(bm25_weight) / (_RRF_K + rank)

        for rank, idx in enumerate(dense_ranked[: max(candidate_k * 2, 30)], start=1):
            rrf_scores[idx] += float(dense_weight) / (_RRF_K + rank)

        fused_indices = sorted(
            candidate_indices,
            key=lambda idx: rrf_scores[idx],
            reverse=True,
        )[:candidate_k]

        hits: list[dict] = []
        for idx in fused_indices:
            chunk = dict(self.chunks[idx])
            chunk["bm25_score"] = float(bm25_all[idx])
            chunk["dense_score"] = dense_scores_map.get(idx, 0.0)
            chunk["rrf_score"] = rrf_scores[idx]
            chunk["score"] = rrf_scores[idx]
            hits.append(chunk)

        if rerank_fn is not None:
            hits, reranked = rerank_fn(query, hits)
        else:
            hits, reranked = _rerank_hits(query, hits, self.rerank_model)

        top_hits = hits[:top_k]
        max_dense_score = (
            max(float(h.get("dense_score", 0.0)) for h in top_hits)
            if top_hits
            else 0.0
        )
        if reranked:
            confidence = float(top_hits[0]["score"]) if top_hits else 0.0
            confidence_metric = "cross_encoder"
        else:
            confidence = max_dense_score
            confidence_metric = "dense_cosine"

        return {
            "results": top_hits,
            "confidence": confidence,
            "dense_confidence": max_dense_score,
            "confidence_metric": confidence_metric,
            "in_kb": True,
            "reranked": reranked,
        }


_cached_index: Optional[KnowledgeBaseIndex] = None
_index_checked = False


def get_kb_index(force_reload: bool = False) -> Optional[KnowledgeBaseIndex]:
    """Load and cache the prebuilt knowledge base index if present."""

    global _cached_index, _index_checked

    if force_reload or not _index_checked:
        _cached_index = KnowledgeBaseIndex.load(RAG_INDEX_DIR)
        _index_checked = True

    return _cached_index


def warmup_rag() -> dict:
    """
    Pre-load the KB index and ONNX models at server startup so the first
    user request does not absorb cold-start model loading latency.
    """

    status = {"index_loaded": False, "embedder_loaded": False, "reranker_loaded": False}

    try:
        status["index_loaded"] = get_kb_index() is not None
    except Exception as error:
        logger.warning("RAG index warm-up failed: %s", error)

    try:
        _get_embedder(RAG_EMBED_MODEL)
        status["embedder_loaded"] = True
    except Exception as error:
        logger.warning("RAG embedder warm-up failed: %s", error)

    if settings.RAG_ENABLE_RERANKER:
        try:
            _get_reranker(RAG_RERANK_MODEL)
            status["reranker_loaded"] = True
        except Exception as error:
            logger.warning("RAG reranker warm-up failed: %s", error)

    return status


def format_citations(hits: list[dict]) -> tuple[str, list[dict]]:
    """Format retrieved guide chunks into numbered citation blocks + metadata."""

    if not hits:
        return "", []

    lines: list[str] = []
    citations: list[dict] = []

    for idx, hit in enumerate(hits, start=1):
        source = hit.get("source", "wikivoyage")
        city = hit.get("city", "")
        section = hit.get("section", "")
        url = hit.get("url", "")
        text = sanitize_untrusted_text(" ".join((hit.get("text") or "").split()), 500)

        if source == "tavily":
            label = f"Tavily Web Guide: {city}" if city else "Tavily Web Guide"
        else:
            label = f"Wikivoyage: {city} > {section}" if section else f"Wikivoyage: {city}"

        lines.append(f"[{idx}] ({label}) {text}")
        citations.append(
            {
                "id": idx,
                "label": label,
                "source": source,
                "city": city,
                "section": section,
                "category": hit.get("category", "overview"),
                "url": url,
                "score": round(float(hit.get("score", 0.0)), 4),
            }
        )

    return "\n\n".join(lines), citations


def _tavily_fallback(query: str, destination: Optional[str]) -> list[dict]:
    from src.mcp_servers.remote import tavily_mcp_search

    search_term = f"{destination} travel guide highlights {query}".strip()
    raw = run_async(tavily_mcp_search(search_term))

    text = raw if isinstance(raw, str) else json.dumps(raw, default=str)
    if not text.strip():
        return []

    return [
        {
            "city": destination or "",
            "section": "Web Travel Guide",
            "category": "overview",
            "text": sanitize_untrusted_text(text, 2000),
            "source": "tavily",
            "url": "",
            "score": 1.0,
        }
    ]


@lru_cache(maxsize=4)
def _get_ondemand_city_index(destination_key: str) -> Optional[KnowledgeBaseIndex]:
    """Fetch, chunk, and embed a single city from Wikivoyage on demand."""

    try:
        from src.rag.build_kb import chunk_wikivoyage_text, fetch_wikivoyage_article

        text, url = fetch_wikivoyage_article(destination_key)
        if not text:
            return None
        city_name = " ".join(destination_key.split()).title()
        chunks = chunk_wikivoyage_text(city_name, text, url)[:80]
        if not chunks:
            return None

        embedder = _get_embedder(RAG_EMBED_MODEL)
        texts = [
            f"{c['city']} {c['section']}: {c['text']}"
            for c in chunks
        ]
        vecs = np.asarray(list(embedder.embed(texts, batch_size=16)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = (vecs / norms).astype(np.float32)
        return KnowledgeBaseIndex(chunks=chunks, embeddings=embeddings, embed_model=RAG_EMBED_MODEL)
    except Exception as error:
        logger.debug("On-demand Wikivoyage indexing failed for %r: %s", destination_key, error)
        return None


_metrics_lock = threading.Lock()
_rag_events: deque[dict] = deque(maxlen=40)
_rag_counters = {
    "total_queries": 0,
    "prebuilt_hits": 0,
    "ondemand_hits": 0,
    "tavily_fallbacks": 0,
    "below_threshold_count": 0,
}


def _record_rag_telemetry(
    destination: Optional[str],
    source_mode: str,
    confidence: float,
    threshold: float,
    reranked: bool,
    below_threshold: bool,
    citations_count: int,
) -> None:
    with _metrics_lock:
        _rag_counters["total_queries"] += 1
        if source_mode == "prebuilt_kb":
            _rag_counters["prebuilt_hits"] += 1
        elif source_mode == "ondemand_kb":
            _rag_counters["ondemand_hits"] += 1
        if source_mode == "tavily_fallback" or "tavily" in source_mode:
            _rag_counters["tavily_fallbacks"] += 1
        if below_threshold:
            _rag_counters["below_threshold_count"] += 1
        _rag_events.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "destination": destination or "unspecified",
                "source_mode": source_mode,
                "confidence": round(float(confidence), 4),
                "threshold": threshold,
                "confidence_metric": "cross_encoder" if reranked else "dense_cosine",
                "passed_calibration": not below_threshold,
                "citations": citations_count,
            }
        )


def get_rag_metrics() -> dict:
    """Return live RAG+ calibration threshold configuration and recent telemetry."""

    with _metrics_lock:
        events = list(_rag_events)
        counters = dict(_rag_counters)
    confs = [e["confidence"] for e in events if e["confidence"] > 0]
    return {
        "config": {
            "confidence_metric": "cross_encoder" if settings.RAG_ENABLE_RERANKER else "dense_cosine",
            "dense_threshold": settings.RAG_MIN_DENSE_CONFIDENCE,
            "rerank_threshold": settings.RAG_MIN_CONFIDENCE,
            "reranker_enabled": settings.RAG_ENABLE_RERANKER,
            "ondemand_kb_enabled": settings.RAG_ENABLE_ONDEMAND_KB,
            "tavily_fallback_enabled": settings.RAG_ENABLE_TAVILY_FALLBACK,
        },
        "counters": counters,
        "mean_observed_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "recent": events[:15],
    }


def retrieve_destination_guide(
    user_query: str,
    destination: Optional[str] = None,
    top_k: int = RAG_TOP_K,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    force_tavily: bool = False,
    rewritten: Optional[dict] = None,
) -> dict:
    """
    Full RAG+ pipeline:
    rewrite query -> hybrid KB search + rerank -> Tavily fallback on low confidence.
    """

    rewritten = rewritten or rewrite_guide_query(user_query, destination=destination)
    search_query = rewritten["search_query"]
    categories = rewritten["categories"]

    index = get_kb_index()
    hits: list[dict] = []
    used_fallback = False
    reranked = False
    confidence = 0.0

    source_mode = "none"
    below_thresh = False
    active_threshold = (
        settings.RAG_MIN_CONFIDENCE
        if settings.RAG_ENABLE_RERANKER
        else settings.RAG_MIN_DENSE_CONFIDENCE
    )

    if index is not None:
        search_out = index.search(
            query=search_query,
            city=destination,
            categories=categories or None,
            top_k=top_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )
        used_ondemand = False
        if (
            settings.RAG_ENABLE_ONDEMAND_KB
            and not search_out["in_kb"]
            and destination
            and destination.strip()
        ):
            ondemand_idx = _get_ondemand_city_index(destination.strip())
            if ondemand_idx is not None:
                search_out = ondemand_idx.search(
                    query=search_query,
                    city=None,
                    categories=categories or None,
                    top_k=top_k,
                    bm25_weight=bm25_weight,
                    dense_weight=dense_weight,
                )
                used_ondemand = True
        hits = search_out["results"]
        confidence = search_out["confidence"]
        reranked = search_out["reranked"]

        active_threshold = (
            settings.RAG_MIN_CONFIDENCE
            if reranked
            else settings.RAG_MIN_DENSE_CONFIDENCE
        )
        has_dense_signal = any(float(h.get("dense_score", 0.0)) > 0.0 for h in hits)
        check_confidence = reranked or has_dense_signal
        below_thresh = bool(hits and check_confidence and confidence < active_threshold)
        if hits and search_out["in_kb"]:
            source_mode = "ondemand_kb" if used_ondemand else "prebuilt_kb"
        low_confidence = (
            not hits
            or not search_out["in_kb"]
            or below_thresh
        )
    else:
        low_confidence = True

    if (low_confidence or force_tavily) and settings.RAG_ENABLE_TAVILY_FALLBACK:
        try:
            fallback_hits = _tavily_fallback(search_query, destination)
            if fallback_hits:
                hits = fallback_hits if not hits else hits + fallback_hits
                used_fallback = True
                source_mode = "tavily_fallback" if source_mode == "none" else f"{source_mode}+tavily"
        except Exception as error:
            logger.warning("Tavily RAG fallback failed: %s", error)

    snippets_text, citations = format_citations(hits)
    _record_rag_telemetry(
        destination=destination,
        source_mode=source_mode,
        confidence=confidence,
        threshold=active_threshold,
        reranked=reranked,
        below_threshold=below_thresh,
        citations_count=len(citations),
    )

    return {
        "snippets_text": snippets_text,
        "citations": citations,
        "used_fallback": used_fallback,
        "reranked": reranked,
        "confidence": confidence,
        "rewritten_query": search_query,
        "categories": categories,
        "llm_calls_used": rewritten["llm_calls"],
    }
