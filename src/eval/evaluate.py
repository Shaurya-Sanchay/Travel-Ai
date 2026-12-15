"""
Evaluation harness reusing TravelAI's retriever, stop extractor, and geocoder.

1. Retrieval Hit@K / MRR@K on a 45-question suite:
   - 30 paraphrased in-KB travel questions (no verbatim snippet copying)
   - 10 out-of-KB destinations (testing KB miss -> Tavily fallback routing)
   - 5 negative/irrelevant queries inside in-KB cities (for confidence tuning)
2. Confidence threshold tuning (RAG_MIN_CONFIDENCE) and RSS memory measurement.
3. Geocode grounding rate (hallucination proxy): fraction of extracted itinerary
   stops that geocode inside the destination, comparing RAG on vs. RAG off.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from typing import Any, Optional

from src.config import settings
from src.geo.geocode import geocode_place
from src.geo.stops import extract_stops
from src.rag.retriever import KnowledgeBaseIndex, get_kb_index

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
    # ---- 5 negative/irrelevant queries inside in-KB cities (for confidence threshold tuning) ----
    {"kind": "negative", "city": "Bangkok", "query": "alpine ski resorts, snowboards, and glacier gondola lifts", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "city": "Zurich", "query": "tropical coral reef scuba diving and palm-fringed surf beaches", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "city": "Prague", "query": "deep-sea whale watching and ocean surfing schools", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "city": "Cairo", "query": "polar bear tundra expeditions and northern lights igloos", "categories": ["activities"], "expected_terms": []},
    {"kind": "negative", "city": "Kathmandu", "query": "Mediterranean cruise ship port terminals and beach clubs", "categories": ["transit"], "expected_terms": []},
]

DEFAULT_GROUNDING_EVAL_QUERIES = [
    {"destination": "Paris", "query": "Plan a 4 day Paris trip in July focused on museums, cafes, and landmarks."},
    {"destination": "Tokyo", "query": "Plan a 5 day Tokyo trip in April focused on temples, markets, and food."},
    {"destination": "Rome", "query": "Plan a 3 day Rome trip in September focused on history and Italian food."},
]


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two coordinates in kilometers."""

    r_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * r_km * math.atan2(math.sqrt(a), math.sqrt(1 - a))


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
    embed_fn: Any = None,
    rerank_fn: Any = None,
) -> dict:
    """
    Compute Hit@K, MRR@K, out-of-KB miss detection, and confidence distributions.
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
    details: list[dict] = []

    for item in questions:
        kind = item.get("kind", "in_kb")
        expected = [t.lower() for t in item.get("expected_terms", [])]
        out = index.search(
            query=item["query"],
            city=item.get("city"),
            categories=item.get("categories"),
            top_k=k,
            embed_fn=embed_fn,
            rerank_fn=rerank_fn,
        )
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
                "city": item.get("city"),
                "query": item["query"],
                "in_kb": out["in_kb"],
                "reranked": out["reranked"],
                "confidence": round(confidence, 4),
                "hit": matched,
                "first_match_rank": first_match_rank,
                "returned": len(results),
            }
        )

    threshold = settings.RAG_MIN_CONFIDENCE
    in_kb_above_thresh = (
        sum(1 for s in in_kb_scores if s >= threshold) if in_kb_scores else 0
    )
    neg_below_thresh = (
        sum(1 for s in negative_scores if s < threshold) if negative_scores else 0
    )

    return {
        "k": k,
        "total_n": len(questions),
        "in_kb_n": in_kb_total,
        "hit_at_k": round(in_kb_hits / in_kb_total, 4) if in_kb_total else 0.0,
        "mrr_at_k": round(in_kb_rr_sum / in_kb_total, 4) if in_kb_total else 0.0,
        "out_of_kb_n": out_of_kb_total,
        "out_of_kb_fallback_rate": (
            round(out_of_kb_missed_cleanly / out_of_kb_total, 4)
            if out_of_kb_total
            else 0.0
        ),
        "negative_n": negative_total,
        "rag_min_confidence": threshold,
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
    max_distance_km: float = 150.0,
) -> dict:
    """
    Cheap hallucination proxy: fraction of extracted itinerary stops that
    successfully geocode inside `destination`.
    """

    stops = extract_stops(itinerary, user_query=destination)
    if not stops:
        return {
            "destination": destination,
            "total_stops": 0,
            "grounded_stops": 0,
            "grounding_rate": 0.0,
            "details": [],
        }

    dest_coords = geocode_place(destination)
    grounded = 0
    details: list[dict] = []

    for stop in stops:
        coords = geocode_place(stop["name"], destination=destination)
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
                in_bounds = distance_km <= max_distance_km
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
        "grounding_rate": round(grounded / total, 4),
        "details": details,
    }


def compare_rag_vs_no_rag(
    queries: Optional[list[dict]] = None,
    max_distance_km: float = 150.0,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate TravelAI RAG retrieval (Hit@K) and geocode grounding."
    )
    parser.add_argument(
        "--mode",
        choices=["retrieval", "grounding", "all"],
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

    if args.mode in ("grounding", "all"):
        report["grounding"] = compare_rag_vs_no_rag()

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
