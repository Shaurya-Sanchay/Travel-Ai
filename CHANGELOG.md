# Changelog

## Unreleased

### Added
- Parallel LangGraph research fan-out (`prepare_research` -> `flight_agent`, `hotel_agent`, `weather_agent`, `destination_guide` in parallel) with `operator.add` reducer on `llm_calls`.
- Server-Sent Events endpoint `POST /api/travel/stream` streaming per-node progress to the UI, plus cold-start status banner for sleeping free-tier instances.
- Production city-radius filter (`geocode_within_destination`, default `50 km`) applied in both `geocode_stops` and `/api/geocode`, plus nearest-neighbor haversine route ordering (`order_day_stops_by_proximity`) and live route distance in `map.js`.
- Progressive lazy browser geocoding (`MAP_LAZY_GEOCODE=true`), streaming markers one by one onto Leaflet maps instead of blocking `/api/travel`.
- Calibrated dense cosine confidence threshold (`RAG_MIN_DENSE_CONFIDENCE=0.62`, derived from a 15-cal / 15-test negative split across 70 queries) when the cross-encoder reranker is disabled.
- On-demand Wikivoyage indexing (`_get_ondemand_city_index`) for cities outside the prebuilt 30-city index.
- Concise follow-up Q&A prompt (`FOLLOWUP_QA_PROMPT`), conditional entry routing (`followup_qa` / `followup_itinerary`), and new-trip detection for prompts like `"now plan <city>"`.
- Calendar export button (`Download Calendar (.ics)`), budget/price estimate disclaimers, Groq fallback model (`GROQ_FALLBACK_MODEL`), `MAX_USER_MESSAGE_CHARS` cap, prompt-injection sanitization, `/api/feedback` rate limiting, and `ruff` linting + golden regression suite in CI.
- Citation faithfulness evaluation mode (`--mode faithfulness`) and Architecture Decision Records (`docs/DECISIONS.md`).

### Fixed
- Restricted contextual bandit PostgreSQL persistence (`src/rl/bandit.py`) to server `settings.DATABASE_URL` so caller-supplied per-session DB URLs cannot alter shared bandit tables.
- Updated `GEOCODE_USER_AGENT` with the repository URL to comply with Nominatim usage policy and raised timeout to `7s`.
