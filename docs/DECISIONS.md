# Architecture Decision Records

## ADR 001: Disable Cross-Encoder Reranker in Production (`RAG_ENABLE_RERANKER=false`)

- **Context:** We evaluated `Xenova/ms-marco-MiniLM-L-6-v2` over `hybrid_rrf` (`BM25 + BAAI/bge-small-en-v1.5`) on our 70-question retrieval suite (`n=30` in-KB, `n=10` out-of-KB, `n=30` negatives).
- **Observation:** Enabling the cross-encoder *reduced* MRR@5 (`0.9278` vs. `0.9667` for plain `hybrid_rrf`), increased mean query latency ~44x (`659.29 ms` vs. `15.11 ms`), and pushed offline process RSS from `372.80 MB` to `694.91 MB` — above Render's `512 MB` free tier.
- **Decision:** Keep `RAG_ENABLE_RERANKER=false` in Docker/production and calibrate a dense cosine threshold (`RAG_MIN_DENSE_CONFIDENCE=0.62`) directly on `hybrid_rrf`, achieving `96.7%` negative rejection (`14/15` cal, `15/15` test) while staying at `285–297 MiB` container RAM.

## ADR 002: Lazy Browser Geocoding + `50 km` City-Radius Filter

- **Context:** Blocking `/api/travel` while calling Nominatim sequentially at `1.05s` per stop added `25–54 s` to cold plans, and unfiltered fallback hits occasionally placed namesake stops thousands of kilometers outside the destination.
- **Decision:** `map_stops` now checks only Redis cache synchronously (`map_ms ~2.3 s`), returns uncached `pending_stops`, and lets [map.js](../frontend/static/js/map.js) plot markers lazily through `/api/geocode`. Both server stops and `/api/geocode` enforce `geocode_within_destination` (`max_radius_km=50.0`), discarding off-continent matches.

## ADR 003: Single-Step LinUCB Contextual Bandit Scoped to Server DB

- **Context:** Strategy selection (`hybrid_balanced`, `semantic_deep`, `keyword_focused`, `hybrid_plus_web`) occurs once per query without MDP state transitions. Using caller session `DATABASE_URL` inside `_get_db_connection()` also risked letting session users redirect shared bandit persistence.
- **Decision:** Treat and document the policy honestly as a single-step contextual bandit (not full RL), lock persistence strictly to server `settings.DATABASE_URL`, and rate-limit `POST /api/feedback` (`20 req / 60s`).

## ADR 004: Parallel LangGraph Research Fan-Out + Follow-up Routing

- **Context:** `flight_agent`, `hotel_agent`, `weather_agent`, and `destination_guide` all depend only on `user_query` and `use_rag`, yet executed serially while follow-up messages re-ran the full pipeline.
- **Decision:** Route fresh trips through `prepare_research` to run all 4 independent agents in parallel (merging `llm_calls` with `operator.add`), and route follow-ups on existing checkpoints straight to `itinerary_agent` or a concise `final_agent` Q&A path.
