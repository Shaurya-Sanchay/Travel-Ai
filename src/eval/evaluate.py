"""
Evaluation harness reusing TravelAI's retriever, stop extractor, and geocoder.

1. Retrieval Hit@K / MRR@K on a 70-question suite:
   - 30 paraphrased in-KB travel questions (no verbatim snippet copying)
   - 10 out-of-KB destinations (testing missing-city -> Tavily fallback routing)
   - 30 negative/irrelevant queries inside in-KB cities (15 calibration + 15 held-out test)
2. Confidence threshold tuning (dense cosine & cross-encoder) and RSS memory profiling.
3. Geocode grounding rate with strict city-radius bounds (default 35 km), comparing RAG on vs. off.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
from typing import Any, Optional

from src.config import settings
from src.geo.geocode import geocode_place, haversine_km
from src.geo.stops import extract_stops
from src.rag.retriever import KnowledgeBaseIndex, get_kb_index
from src.rl.bandit import LinUCBBandit, RETRIEVAL_ARMS

DEFAULT_RETRIEVAL_EVAL_SET = [
    # ---- 30 paraphrased in-KB questions ----
    {"kind": "in_kb", "city": "Paris", "query": "iconic iron monument and world-renowned painting galleries along the river", "categories": ["sights"], "expected_terms": ["louvre", "eiffel", "orsay", "seine"]},
    {"kind": "in_kb", "city": "Paris", "query": "getting from Charles de Gaulle airport into central neighborhoods by train", "categories": ["transit"], "expected_terms": ["rer", "metro", "charles de gaulle", "cdg", "train"]},
    {"kind": "in_kb", "city": "Tokyo", "query": "ancient Buddhist temple in Asakusa and forested Shinto shrine near Harajuku", "categories": ["sights"], "expected_terms": ["senso", "asakusa", "meiji", "shrine"]},
    {"kind": "in_kb", "city": "Tokyo", "query": "fresh seafood stalls, ramen alleys, and casual late-night izakaya dining", "categories": ["food"], "expected_terms": ["tsukiji", "ramen", "izakaya", "sushi", "shinjuku"]},
    {"kind": "in_kb", "city": "Kyoto", "query": "hillside vermilion shrine gates, bamboo forest walk, and historic wooden geisha lanes", "categories": ["sights", "activities"], "expected_terms": ["fushimi", "arashiyama", "gion", "kiyomizu"]},
    {"kind": "in_kb", "city": "Kyoto", "query": "traditional Japanese multi-course dining and green tea sweets", "categories": ["food"], "expected_terms": ["kaiseki", "tofu", "matcha", "nishiki", "tea"]},
    {"kind": "in_kb", "city": "Bangkok", "query": "spicy street noodles, night markets, and boat rides along the main river", "categories": ["food", "transit"], "expected_terms": ["chao phraya", "pad thai", "boat", "market", "chinatown"]},
    {"kind": "in_kb", "city": "Bangkok", "query": "gilded royal palace compound and reclining Buddha temple", "categories": ["sights"], "expected_terms": ["grand palace", "wat pho", "wat arun", "emerald buddha"]},
    {"kind": "in_kb", "city": "Singapore", "query": "futuristic waterfront conservatories, hawker stalls, and orchard shopping street", "categories": ["sights", "food", "shopping"], "expected_terms": ["gardens by the bay", "hawker", "marina bay", "orchard"]},
    {"kind": "in_kb", "city": "London", "query": "riding the subway with contactless payment and visiting free national museums", "categories": ["transit", "sights"], "expected_terms": ["underground", "tube", "oyster", "british museum"]},
    {"kind": "in_kb", "city": "London", "query": "historic riverside fortress, royal palace guard, and West End shows", "categories": ["sights", "activities"], "expected_terms": ["tower of london", "buckingham", "west end", "thames"]},
    {"kind": "in_kb", "city": "Rome", "query": "imperial amphitheater, ancient civic ruins, and domed temple in the center", "categories": ["sights"], "expected_terms": ["colosseum", "forum", "pantheon", "vatican"]},
    {"kind": "in_kb", "city": "Rome", "query": "authentic Roman pasta dishes, espresso bars, and neighborhood trattorias", "categories": ["food"], "expected_terms": ["carbonara", "cacio", "trastevere", "gelato", "pizza"]},
    {"kind": "in_kb", "city": "Barcelona", "query": "unfinished modernist basilica, mosaic hilltop park, and pedestrian boulevard", "categories": ["sights"], "expected_terms": ["sagrada", "gaudi", "park guell", "rambla"]},
    {"kind": "in_kb", "city": "Barcelona", "query": "tapas bars, seafood paella, and lively coastal neighborhood", "categories": ["food"], "expected_terms": ["tapas", "boqueria", "paella", "barceloneta"]},
    {"kind": "in_kb", "city": "Amsterdam", "query": "renting two wheels to ride beside historic waterways and famous Dutch art galleries", "categories": ["sights", "transit"], "expected_terms": ["rijksmuseum", "anne frank", "canal", "bike", "bicycle"]},
    {"kind": "in_kb", "city": "Prague", "query": "medieval hilltop royal complex overlooking a stone pedestrian river crossing", "categories": ["sights"], "expected_terms": ["charles bridge", "prague castle", "old town", "vltava"]},
    {"kind": "in_kb", "city": "Bali", "query": "inland terraced rice hills, cliffside sea shrines, and surf beaches", "categories": ["sights", "activities"], "expected_terms": ["ubud", "uluwatu", "tanah lot", "seminyak", "kuta"]},
    {"kind": "in_kb", "city": "Istanbul", "query": "Byzantine domed monument, Ottoman palace, and covered spice bazaar", "categories": ["sights", "shopping"], "expected_terms": ["hagia sophia", "topkapi", "grand bazaar", "blue mosque"]},
    {"kind": "in_kb", "city": "Lisbon", "query": "steep yellow streetcars, tiled hillside quarters, and custard pastries", "categories": ["transit", "food", "sights"], "expected_terms": ["tram", "alfama", "belem", "pastel", "pasteis"]},
    {"kind": "in_kb", "city": "Berlin", "query": "Cold War barrier remains, neoclassical gate, and museum island", "categories": ["sights"], "expected_terms": ["brandenburg", "berlin wall", "museum island", "east side"]},
    {"kind": "in_kb", "city": "Dubai", "query": "world's tallest skyscraper, desert dune excursions, and traditional creek boats", "categories": ["sights", "activities"], "expected_terms": ["burj khalifa", "abra", "creek", "desert", "mall"]},
    {"kind": "in_kb", "city": "New York City", "query": "green park oasis, Broadway theaters, and ferry to a harbor monument", "categories": ["sights", "activities"], "expected_terms": ["central park", "statue of liberty", "broadway", "manhattan"]},
    {"kind": "in_kb", "city": "San Francisco", "query": "suspension bridge over the bay, steep cable streetcars, and island prison tour", "categories": ["sights", "transit"], "expected_terms": ["golden gate", "alcatraz", "cable car", "fisherman"]},
    {"kind": "in_kb", "city": "Sydney", "query": "sail-shaped harbor performing arts center and coastal beach walk", "categories": ["sights", "activities"], "expected_terms": ["opera house", "harbour bridge", "bondi", "ferry"]},
    {"kind": "in_kb", "city": "Seoul", "query": "Joseon royal palaces, hanok village alleys, and Korean barbecue districts", "categories": ["sights", "food"], "expected_terms": ["gyeongbokgung", "bukchon", "myeongdong", "kimchi", "barbecue"]},
    {"kind": "in_kb", "city": "Marrakech", "query": "bustling evening main square, labyrinthine souks, and desert courtyard stays", "categories": ["sights", "shopping", "hotels"], "expected_terms": ["jemaa", "djemaa", "medina", "souk", "riad"]},
    {"kind": "in_kb", "city": "Vienna", "query": "imperial Habsburg palaces, grand opera house, and historic coffeehouses", "categories": ["sights", "food"], "expected_terms": ["schonbrunn", "hofburg", "coffee", "sachertorte", "opera"]},
    {"kind": "in_kb", "city": "Hanoi", "query": "lake in the Old Quarter, water puppetry, and steaming beef noodle soup", "categories": ["sights", "food"], "expected_terms": ["hoan kiem", "old quarter", "pho", "bun cha", "ho chi minh"]},
    {"kind": "in_kb", "city": "Kathmandu", "query": "medieval brick squares, hilltop monkey temple, and Himalayan trekking gear", "categories": ["sights", "shopping"], "expected_terms": ["durbar", "swayambhunath", "boudhanath", "thamel"]},
    # ---- 10 out-of-KB destinations (should report in_kb=False -> Tavily fallback) ----
    {"kind": "out_of_kb", "city": "Santorini", "query": "whitewashed caldera villages and sunset views in Oia", "categories": ["sights"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Queenstown", "query": "bungee jumping, Milford Sound day trips, and lakeside walks", "categories": ["activities"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Petra", "query": "ancient rose-red rock-cut treasury and canyon walk", "categories": ["sights"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Dubrovnik", "query": "walking the medieval Adriatic city walls and cable car views", "categories": ["sights"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Banff", "query": "glacial turquoise lakes and Rocky Mountain hiking trails", "categories": ["activities"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Buenos Aires", "query": "tango shows, La Boca murals, and steakhouses", "categories": ["activities", "food"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Cusco", "query": "Inca stonework, Sacred Valley ruins, and Machu Picchu trains", "categories": ["sights", "transit"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Nairobi", "query": "national park safari near the city and giraffe center", "categories": ["activities"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Edinburgh", "query": "volcanic castle rock, Royal Mile closes, and Arthur's Seat hike", "categories": ["sights"], "expected_terms": []},
    {"kind": "out_of_kb", "city": "Stockholm", "query": "Gamla Stan cobblestone lanes and Vasa warship museum", "categories": ["sights"], "expected_terms": []},
    # ---- 30 negative/irrelevant queries inside in-KB cities (15 cal + 15 held-out test) ----
    {"kind": "negative", "split": "cal", "city": "Bangkok", "query": "alpine ski resorts, snowboards, and glacier gondola lifts", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Zurich", "query": "tropical coral reef scuba diving and palm-fringed surf beaches", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Prague", "query": "deep-sea whale watching and ocean surfing schools", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Cairo", "query": "polar bear tundra expeditions and northern lights igloos", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Kathmandu", "query": "Mediterranean cruise ship port terminals and beach clubs", "categories": ["transit"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Paris", "query": "active volcano crater hiking and hot lava viewing tours", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Tokyo", "query": "African Savanna Big Five jeep safaris and Serengeti tented camps", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "London", "query": "Sahara camel trekking across sand dunes at sunset", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Singapore", "query": "downhill ice climbing and frozen waterfall dog sledding", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Dubai", "query": "cloud forest zip-lining and Andean llama sanctuaries", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Amsterdam", "query": "whitewater canyon rafting down Grand Canyon rapids", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Vienna", "query": "surfing Pacific barrels and tropical hibiscus luaus", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Hanoi", "query": "Antarctic icebreaker cruises to emperor penguin rookeries", "categories": ["sights"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Seoul", "query": "PyTorch CUDA kernel profiling and GPU tensor core benchmarks", "categories": ["overview"], "expected_terms": []},
    {"kind": "negative", "split": "cal", "city": "Rome", "query": "PostgreSQL B-tree vacuum tuning and WAL replication lag", "categories": ["overview"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Barcelona", "query": "heli-skiing back-country bowls in the Yukon wilderness", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Kyoto", "query": "Amazon rainforest piranha fishing and canopy treehouse lodges", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Lisbon", "query": "high-altitude Himalayan mountaineering base camp permits", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Istanbul", "query": "Norwegian fjord glacier kayaking under midnight sun", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Berlin", "query": "Great Barrier Reef liveaboard snorkeling and coral cays", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Sydney", "query": "dog-sledding across frozen Lapland lakes for aurora views", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Marrakech", "query": "iceberg watching in Newfoundland and polar kayaking", "categories": ["sights"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "New York City", "query": "outback red desert ulcer rock sunrise camel tours", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "San Francisco", "query": "Mongolian steppe yurt horse nomads and Gobi fossil digs", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Bali", "query": "Siberian permafrost mammoth museums and Arctic icebreakers", "categories": ["sights"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Mexico City", "query": "Patagonian granite towers icefield glacier trekking", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Cape Town", "query": "geothermal geyser hot springs inside Arctic volcanic craters", "categories": ["sights"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Reykjavik", "query": "mangrove swamps, Bengal tigers, and humid delta houseboats", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Chiang Mai", "query": "Kubernetes etcd quorum recovery and Helm chart ingress TLS", "categories": ["overview"], "expected_terms": []},
    {"kind": "negative", "split": "test", "city": "Rio de Janeiro", "query": "reactant stoichiometry and organic chemistry NMR spectroscopy", "categories": ["overview"], "expected_terms": []},
]

DEFAULT_GROUNDING_EVAL_QUERIES = [
    {"destination": "Kathmandu", "query": "Plan a 3 day Kathmandu trip focused on temples, heritage squares, and local food."},
    {"destination": "Marrakech", "query": "Plan a 3 day Marrakech trip focused on the medina, gardens, and Moroccan food."},
    {"destination": "Hanoi", "query": "Plan a 3 day Hanoi trip focused on the Old Quarter, lakes, and street food."},
]


def _summarize_scores(scores: list[float]) -> dict:
    if not scores:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": len(scores),
        "min": round(min(scores), 4),
        "median": round(statistics.median(scores), 4),
        "max": round(max(scores), 4),
    }


def evaluate_retrieval_hit_at_k(
    index: KnowledgeBaseIndex,
    eval_set: Optional[list[dict]] = None,
    k: int = 5,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    embed_fn: Any = None,
    rerank_fn: Any = None,
) -> dict:
    """
    Compute Hit@K, MRR@K, latency, out-of-KB miss detection, and confidence distributions.
    """

    questions = eval_set or DEFAULT_RETRIEVAL_EVAL_SET
    if not questions:
        return {
            "k": k,
            "total_n": 0,
            "in_kb_n": 0,
            "hit_at_k": 0.0,
            "mrr_at_k": 0.0,
            "details": [],
        }

    in_kb_hits = 0
    in_kb_rr_sum = 0.0
    in_kb_total = 0
    in_kb_scores: list[float] = []

    out_of_kb_total = 0
    out_of_kb_missed_cleanly = 0

    negative_total = 0
    negative_scores: list[float] = []
    latencies_ms: list[float] = []
    details: list[dict] = []

    for item in questions:
        kind = item.get("kind", "in_kb")
        expected = [t.lower() for t in item.get("expected_terms", [])]
        t0 = time.perf_counter()
        out = index.search(
            query=item["query"],
            city=item.get("city"),
            categories=item.get("categories"),
            top_k=k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
            embed_fn=embed_fn,
            rerank_fn=rerank_fn,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        results = out["results"]
        confidence = float(out["confidence"])

        first_match_rank: Optional[int] = None
        if expected:
            for rank, chunk in enumerate(results, start=1):
                haystack = f"{chunk.get('section', '')} {chunk.get('text', '')}".lower()
                if any(term in haystack for term in expected):
                    first_match_rank = rank
                    break

        matched = first_match_rank is not None
        if kind == "in_kb":
            in_kb_total += 1
            in_kb_scores.append(confidence)
            if matched:
                in_kb_hits += 1
                in_kb_rr_sum += 1.0 / first_match_rank
        elif kind == "out_of_kb":
            out_of_kb_total += 1
            if not out["in_kb"]:
                out_of_kb_missed_cleanly += 1
        elif kind == "negative":
            negative_total += 1
            negative_scores.append(confidence)

        details.append(
            {
                "kind": kind,
                "split": item.get("split", "all"),
                "city": item.get("city"),
                "query": item["query"],
                "in_kb": out["in_kb"],
                "reranked": out["reranked"],
                "confidence": round(confidence, 4),
                "confidence_metric": out.get("confidence_metric", "cross_encoder" if out["reranked"] else "dense_cosine"),
                "hit": matched,
                "first_match_rank": first_match_rank,
                "returned": len(results),
            }
        )

    uses_reranker = any(d.get("reranked") for d in details)
    threshold = settings.RAG_MIN_CONFIDENCE if uses_reranker else settings.RAG_MIN_DENSE_CONFIDENCE
    in_kb_above_thresh = (
        sum(1 for s in in_kb_scores if s >= threshold) if in_kb_scores else 0
    )
    neg_below_thresh = (
        sum(1 for s in negative_scores if s < threshold) if negative_scores else 0
    )

    sorted_lats = sorted(latencies_ms)
    p95_idx = min(len(sorted_lats) - 1, max(0, int(math.ceil(0.95 * len(sorted_lats))) - 1))

    return {
        "k": k,
        "total_n": len(questions),
        "in_kb_n": in_kb_total,
        "hit_at_k": round(in_kb_hits / in_kb_total, 4) if in_kb_total else 0.0,
        "mrr_at_k": round(in_kb_rr_sum / in_kb_total, 4) if in_kb_total else 0.0,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(sorted_lats[p95_idx], 2) if sorted_lats else 0.0,
        "out_of_kb_n": out_of_kb_total,
        "out_of_kb_fallback_rate": (
            round(out_of_kb_missed_cleanly / out_of_kb_total, 4)
            if out_of_kb_total
            else 0.0
        ),
        "negative_n": negative_total,
        "confidence_metric": "cross_encoder" if uses_reranker else "dense_cosine",
        "confidence_threshold": threshold,
        "in_kb_kept_rate": (
            round(in_kb_above_thresh / in_kb_total, 4) if in_kb_total else 0.0
        ),
        "negative_rejected_rate": (
            round(neg_below_thresh / negative_total, 4) if negative_total else 0.0
        ),
        "confidence_stats": {
            "in_kb": _summarize_scores(in_kb_scores),
            "negative": _summarize_scores(negative_scores),
        },
        "details": details,
    }


def compute_geocode_grounding(
    itinerary: str,
    destination: str,
    max_distance_km: float = 35.0,
) -> dict:
    """
    Proxy check: fraction of extracted itinerary stops that geocode within
    `max_distance_km` of `destination`'s center.
    """

    stops = extract_stops(itinerary, user_query=destination)
    if not stops:
        return {
            "destination": destination,
            "total_stops": 0,
            "grounded_stops": 0,
            "out_of_radius_stops": 0,
            "grounding_rate": 0.0,
            "median_distance_km": None,
            "max_distance_km_observed": None,
            "details": [],
        }

    dest_coords = geocode_place(destination)
    grounded = 0
    out_of_radius = 0
    distances: list[float] = []
    details: list[dict] = []

    for stop in stops:
        coords = geocode_place(stop["name"], destination=stop.get("city") or destination)
        in_bounds = False
        distance_km: Optional[float] = None

        if coords is not None:
            if dest_coords is not None:
                distance_km = round(
                    haversine_km(
                        dest_coords["lat"],
                        dest_coords["lng"],
                        coords["lat"],
                        coords["lng"],
                    ),
                    2,
                )
                distances.append(distance_km)
                in_bounds = distance_km <= max_distance_km
                if not in_bounds:
                    out_of_radius += 1
            else:
                in_bounds = True

        if in_bounds:
            grounded += 1

        details.append(
            {
                "name": stop["name"],
                "day": stop["day"],
                "category": stop["category"],
                "geocoded": coords is not None,
                "in_destination": in_bounds,
                "distance_km": distance_km,
            }
        )

    total = len(stops)
    return {
        "destination": destination,
        "total_stops": total,
        "grounded_stops": grounded,
        "out_of_radius_stops": out_of_radius,
        "grounding_rate": round(grounded / total, 4),
        "median_distance_km": round(statistics.median(distances), 2) if distances else None,
        "max_distance_km_observed": round(max(distances), 2) if distances else None,
        "details": details,
    }


def compare_rag_vs_no_rag(
    queries: Optional[list[dict]] = None,
    max_distance_km: float = 35.0,
    pause_seconds: float = 12.0,
) -> dict:
    """Run the travel graph with RAG on vs. off and compare geocode grounding and latency."""

    from src.graph.runner import run_travel_agent

    cases = queries or DEFAULT_GROUNDING_EVAL_QUERIES
    per_query: list[dict] = []
    rag_on_totals = {"stops": 0, "grounded": 0, "guide_ms": 0, "map_ms": 0}
    rag_off_totals = {"stops": 0, "grounded": 0, "guide_ms": 0, "map_ms": 0}

    for idx, case in enumerate(cases, start=1):
        query = case["query"]
        dest = case["destination"]

        on_res = run_travel_agent(
            query,
            thread_id=f"eval_rag_on_{idx}",
            use_rag=True,
        )
        if pause_seconds > 0:
            time.sleep(pause_seconds)

        off_res = run_travel_agent(
            query,
            thread_id=f"eval_rag_off_{idx}",
            use_rag=False,
        )
        if pause_seconds > 0 and idx < len(cases):
            time.sleep(pause_seconds)

        on_g = compute_geocode_grounding(
            on_res.get("itinerary", ""),
            dest,
            max_distance_km=max_distance_km,
        )
        off_g = compute_geocode_grounding(
            off_res.get("itinerary", ""),
            dest,
            max_distance_km=max_distance_km,
        )

        on_t = on_res.get("timings_ms") or {}
        off_t = off_res.get("timings_ms") or {}

        rag_on_totals["stops"] += on_g["total_stops"]
        rag_on_totals["grounded"] += on_g["grounded_stops"]
        rag_on_totals["guide_ms"] += int(on_t.get("guide_ms", 0))
        rag_on_totals["map_ms"] += int(on_t.get("map_ms", 0))

        rag_off_totals["stops"] += off_g["total_stops"]
        rag_off_totals["grounded"] += off_g["grounded_stops"]
        rag_off_totals["guide_ms"] += int(off_t.get("guide_ms", 0))
        rag_off_totals["map_ms"] += int(off_t.get("map_ms", 0))

        per_query.append(
            {
                "destination": dest,
                "query": query,
                "rag_on": on_g,
                "rag_off": off_g,
                "timings_ms": {"rag_on": on_t, "rag_off": off_t},
            }
        )

    on_rate = (
        round(rag_on_totals["grounded"] / rag_on_totals["stops"], 4)
        if rag_on_totals["stops"]
        else 0.0
    )
    off_rate = (
        round(rag_off_totals["grounded"] / rag_off_totals["stops"], 4)
        if rag_off_totals["stops"]
        else 0.0
    )

    return {
        "n": len(cases),
        "rag_on": {**rag_on_totals, "grounding_rate": on_rate},
        "rag_off": {**rag_off_totals, "grounding_rate": off_rate},
        "delta_grounding_rate": round(on_rate - off_rate, 4),
        "per_query": per_query,
    }


def _current_rss_mb() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    return round(usage / (1024 * 1024 if sys.platform == "darwin" else 1024), 2)


def benchmark_confidence_sweep(
    details: list[dict],
    thresholds: tuple[float, ...] = (-12.0, -10.5, -9.5, -8.0, -5.0, 0.0),
    split: Optional[str] = None,
) -> list[dict]:
    """Sweep confidence threshold values across scored in-KB and negative queries."""

    in_kb_scores = [d["confidence"] for d in details if d.get("kind") == "in_kb"]
    neg_scores = [
        d["confidence"]
        for d in details
        if d.get("kind") == "negative" and (split is None or d.get("split") == split)
    ]

    rows: list[dict] = []
    for thresh in thresholds:
        kept = (
            round(sum(1 for s in in_kb_scores if s >= thresh) / len(in_kb_scores), 4)
            if in_kb_scores
            else 0.0
        )
        rejected = (
            round(sum(1 for s in neg_scores if s < thresh) / len(neg_scores), 4)
            if neg_scores
            else 0.0
        )
        rows.append(
            {
                "threshold": thresh,
                "in_kb_kept_rate": kept,
                "negative_rejected_rate": rejected,
            }
        )
    return rows


def benchmark_retrieval_ablation(
    index: KnowledgeBaseIndex,
    eval_set: Optional[list[dict]] = None,
    k: int = 5,
    embed_fn: Any = None,
    include_reranker: bool = True,
) -> dict:
    """
    Compare BM25-only, Vector-only, Hybrid RRF, and Hybrid RRF + Reranker
    on the same query set.
    """

    modes = [
        ("bm25_only", 1.0, 0.0, False),
        ("vector_only", 0.0, 1.0, False),
        ("hybrid_rrf", 1.0, 1.0, False),
    ]
    if include_reranker:
        modes.append(("hybrid_plus_reranker", 1.0, 1.0, True))

    original_rerank = settings.RAG_ENABLE_RERANKER
    results: dict[str, Any] = {}
    sweep: list[dict] = []
    dense_sweep_cal: list[dict] = []
    dense_sweep_test: list[dict] = []

    try:
        for label, bm25_w, dense_w, use_rerank in modes:
            settings.RAG_ENABLE_RERANKER = use_rerank
            out = evaluate_retrieval_hit_at_k(
                index,
                eval_set=eval_set,
                k=k,
                bm25_weight=bm25_w,
                dense_weight=dense_w,
                embed_fn=embed_fn,
                rerank_fn=(None if use_rerank else (lambda _, hits: (hits, False))),
            )
            summary = {key: val for key, val in out.items() if key != "details"}
            results[label] = summary
            if label == "hybrid_rrf":
                dense_thresholds = (0.45, 0.50, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65)
                dense_sweep_cal = benchmark_confidence_sweep(
                    out["details"], thresholds=dense_thresholds, split="cal"
                )
                dense_sweep_test = benchmark_confidence_sweep(
                    out["details"], thresholds=dense_thresholds, split="test"
                )
            if use_rerank:
                sweep = benchmark_confidence_sweep(out["details"])
    finally:
        settings.RAG_ENABLE_RERANKER = original_rerank

    return {
        "k": k,
        "modes": results,
        "dense_confidence_sweep_cal": dense_sweep_cal,
        "dense_confidence_sweep_test": dense_sweep_test,
        "rerank_confidence_sweep": sweep,
    }


def benchmark_linucb_bandit(rounds: int = 200, seed: int = 42) -> dict:
    """
    Offline simulation comparing LinUCB vs. Fixed hybrid_balanced vs. Random arm
    selection across 3 realistic travel query regimes.
    """

    rng = random.Random(seed)
    regimes = [
        # (context_features, expected_reward_by_arm)
        (
            [1.0, 1.0, 0.0, 1.0, 0.7, 1.0],  # paraphrased in-KB trip
            {
                "hybrid_balanced": 0.78,
                "semantic_deep": 0.92,
                "keyword_focused": 0.68,
                "hybrid_plus_web": 0.72,
            },
        ),
        (
            [1.0, 1.0, 1.0, 0.0, 0.4, 0.0],  # multi-city keyword trip
            {
                "hybrid_balanced": 0.76,
                "semantic_deep": 0.65,
                "keyword_focused": 0.90,
                "hybrid_plus_web": 0.74,
            },
        ),
        (
            [1.0, 0.0, 0.0, 1.0, 0.5, 1.0],  # out-of-KB destination needing web
            {
                "hybrid_balanced": 0.45,
                "semantic_deep": 0.42,
                "keyword_focused": 0.40,
                "hybrid_plus_web": 0.88,
            },
        ),
    ]

    bandit = LinUCBBandit(alpha=settings.RL_ALPHA)
    arm_names = [a.name for a in RETRIEVAL_ARMS]

    linucb_rewards: list[float] = []
    fixed_rewards: list[float] = []
    random_rewards: list[float] = []
    optimal_hits_tail: list[int] = []
    oracle_total = 0.0

    for step in range(rounds):
        features, reward_map = rng.choice(regimes)
        best_arm = max(reward_map, key=lambda name: reward_map[name])
        oracle_r = reward_map[best_arm]
        oracle_total += oracle_r

        noise = rng.gauss(0.0, 0.03)
        chosen_arm, _ = bandit.select_arm(features)
        r_linucb = max(0.0, min(1.0, reward_map[chosen_arm.name] + noise))
        bandit.update(chosen_arm.name, features, r_linucb)
        linucb_rewards.append(r_linucb)

        if step >= max(0, rounds - 50):
            optimal_hits_tail.append(1 if chosen_arm.name == best_arm else 0)

        r_fixed = max(0.0, min(1.0, reward_map["hybrid_balanced"] + noise))
        fixed_rewards.append(r_fixed)

        rand_arm = rng.choice(arm_names)
        r_rand = max(0.0, min(1.0, reward_map[rand_arm] + noise))
        random_rewards.append(r_rand)

    linucb_total = sum(linucb_rewards)
    fixed_total = sum(fixed_rewards)
    random_total = sum(random_rewards)

    return {
        "rounds": rounds,
        "oracle_mean_reward": round(oracle_total / rounds, 4),
        "linucb": {
            "mean_reward": round(linucb_total / rounds, 4),
            "cumulative_regret": round(oracle_total - linucb_total, 2),
            "optimal_arm_rate_last_50": round(
                sum(optimal_hits_tail) / len(optimal_hits_tail), 4
            )
            if optimal_hits_tail
            else 0.0,
            "arm_pulls": {k: v["pulls"] for k, v in bandit.stats()["arms"].items()},
        },
        "fixed_hybrid_balanced": {
            "mean_reward": round(fixed_total / rounds, 4),
            "cumulative_regret": round(oracle_total - fixed_total, 2),
        },
        "random": {
            "mean_reward": round(random_total / rounds, 4),
            "cumulative_regret": round(oracle_total - random_total, 2),
        },
    }


_CITE_TAG_RE = re.compile(r"\[(\d+)\]")


def evaluate_citation_faithfulness(
    answer: str,
    snippets_text: str,
    citations: list[dict],
    judge_llm: Any = None,
) -> dict:
    """
    Audit inline citation validity (`[k]` tags vs. retrieved citations) and,
    when `judge_llm` is provided, run a claim-support check against source text.
    """

    valid_ids = {int(c["id"]) for c in citations if "id" in c}
    found_tags = [int(m) for m in _CITE_TAG_RE.findall(answer or "")]
    used_valid = sorted({t for t in found_tags if t in valid_ids})
    invalid_tags = sorted({t for t in found_tags if t not in valid_ids})

    cited_lines = [
        line.strip()
        for line in (answer or "").splitlines()
        if _CITE_TAG_RE.search(line)
    ]

    report: dict[str, Any] = {
        "total_citations_available": len(valid_ids),
        "citation_tags_emitted": len(found_tags),
        "valid_cited_ids": used_valid,
        "invalid_tag_ids": invalid_tags,
        "valid_tag_ratio": round(
            sum(1 for t in found_tags if t in valid_ids) / len(found_tags), 4
        )
        if found_tags
        else 0.0,
        "cited_lines_count": len(cited_lines),
        "judge_score_1_to_5": None,
        "judge_notes": None,
    }

    if judge_llm is not None and cited_lines and snippets_text:
        prompt = (
            "Score how faithfully the cited claims below are supported by the numbered source snippets "
            "from 1 (unsupported/fabricated) to 5 (fully supported). Reply ONLY as JSON: "
            '{"score": <int 1-5>, "notes": "<brief reason>"}.\n\n'
            f"Sources:\n{snippets_text[:3000]}\n\n"
            f"Cited Lines:\n" + "\n".join(cited_lines[:20])
        )
        try:
            raw = judge_llm.invoke(prompt)
            text = getattr(raw, "content", str(raw))
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                report["judge_score_1_to_5"] = int(parsed.get("score"))
                report["judge_notes"] = str(parsed.get("notes", ""))[:300]
        except Exception as error:
            report["judge_notes"] = f"Judge failed: {error}"

    return report


def compare_citation_faithfulness(
    queries: Optional[list[dict]] = None,
    use_judge: bool = True,
) -> dict:
    """Run live trips and audit citation validity + LLM-judge faithfulness."""

    from src.clients.llm import get_llm
    from src.graph.runner import run_travel_agent
    from src.rag.retriever import retrieve_destination_guide

    cases = queries or DEFAULT_GROUNDING_EVAL_QUERIES[:2]
    judge = get_llm() if use_judge else None
    rows: list[dict] = []

    for idx, case in enumerate(cases, start=1):
        res = run_travel_agent(case["query"], thread_id=f"eval_faith_{idx}", use_rag=True)
        guide_out = retrieve_destination_guide(case["query"], destination=case["destination"])
        audit = evaluate_citation_faithfulness(
            answer=res.get("itinerary") or res.get("answer", ""),
            snippets_text=guide_out.get("snippets_text", ""),
            citations=res.get("guide_citations", []),
            judge_llm=judge,
        )
        rows.append({"destination": case["destination"], **audit})

    scored = [r["judge_score_1_to_5"] for r in rows if r["judge_score_1_to_5"] is not None]
    return {
        "n": len(rows),
        "mean_valid_tag_ratio": round(statistics.mean(r["valid_tag_ratio"] for r in rows), 4)
        if rows
        else 0.0,
        "mean_judge_score": round(statistics.mean(scored), 2) if scored else None,
        "per_query": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate TravelAI RAG retrieval (Hit@K), benchmarks, faithfulness, and geocode grounding."
    )
    parser.add_argument(
        "--mode",
        choices=["retrieval", "grounding", "benchmark", "faithfulness", "all"],
        default="retrieval",
        help="Which evaluation to run.",
    )
    parser.add_argument("--k", type=int, default=5, help="Cutoff K for Hit@K.")
    args = parser.parse_args()

    report: dict[str, Any] = {}

    if args.mode in ("retrieval", "all"):
        index = get_kb_index()
        if index is None:
            report["retrieval"] = {
                "error": "Knowledge base index not found. Run `python -m src.rag.build_kb` first."
            }
        else:
            report["retrieval"] = evaluate_retrieval_hit_at_k(index, k=args.k)
            report["peak_rss_mb"] = _current_rss_mb()

    if args.mode in ("benchmark", "all"):
        index = get_kb_index()
        if index is None:
            report["retrieval_ablation"] = {
                "error": "Knowledge base index not found. Run `python -m src.rag.build_kb` first."
            }
        else:
            report["retrieval_ablation"] = benchmark_retrieval_ablation(index, k=args.k)
            report["peak_rss_mb"] = _current_rss_mb()
        report["rl_bandit_simulation"] = benchmark_linucb_bandit()

    if args.mode in ("grounding", "all"):
        report["grounding"] = compare_rag_vs_no_rag()

    if args.mode in ("faithfulness", "all"):
        report["faithfulness"] = compare_citation_faithfulness()

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
