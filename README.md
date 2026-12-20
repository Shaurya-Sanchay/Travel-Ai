<h1 align="center">TravelAI</h1>

<p align="center">
  <a href="https://travelai-api-41pj.onrender.com"><img src="https://img.shields.io/badge/demo-live%20on%20Render-0d9488.svg" alt="Live Demo"></a>
  <a href="https://github.com/Shaurya-Sanchay/Travel-Ai/actions"><img src="https://github.com/Shaurya-Sanchay/Travel-Ai/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="https://travelai-api-41pj.onrender.com"><strong>Live Demo: travelai-api-41pj.onrender.com</strong></a>
</p>

---

<p align="center"> A multi-agent AI travel planner. Describe the trip you want in
    plain English and get back flights, hotels, weather and a day-by-day
    itinerary — researched for you in about a minute.
    <br>
</p>

## 📝 Table of Contents

- [About](#about)
- [Getting Started](#getting_started)
- [Usage](#usage)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Authors](#authors)
- [Acknowledgements](#acknowledgement)

## 🧐 About <a name = "about"></a>

Planning a trip usually means juggling half a dozen browser tabs — one for flights, another for hotels, a third for the weather, and a notes app where you try to fit it all into a sensible order. TravelAI collapses that into a single conversation. You describe the trip you want in your own words, the way you'd describe it to a friend — *"Plan a 10 day Europe trip from India in April, mid-range budget"* — and a team of AI specialists goes and researches it. One looks into flights, another finds places to stay, another checks what the weather will be doing while you're there. Their findings are then pulled together into a single plan you can actually act on, complete with a day-by-day schedule and a cost estimate. The result is a trip plan in about a minute, rather than an afternoon of research. Each part of the trip gets its own attention:

| | |
|---|---|
| ✈️ **Flights** | Likely airports, airlines on the route, typical duration and fare range |
| 🏨 **Hotels** | Accommodation options matched to your destination and budget |
| 🌤️ **Weather** | Current conditions and the forecast, with travel advice |
| 📚 **Destination Guide (RAG+)** | Cited local tips from Wikivoyage (hybrid BM25 + ONNX vectors + calibrated dense-cosine confidence, with Tavily fallback) |
| 🗺️ **Itinerary** | A realistic day-by-day plan grounded in retrieved guide snippets |
| 📍 **Interactive Map** | Extracted itinerary stops plotted by day on Leaflet + OpenStreetMap (lazy browser geocoding via `/api/geocode`) |
| 💰 **Budget** | An estimated breakdown of what the trip will cost |

Plans are saved as you go, so you can reopen a trip later and ask follow-up
questions without starting over.

## 🏁 Getting Started <a name = "getting_started"></a>

These instructions will get you a copy of the project up and running on your
local machine.

### Prerequisites

You'll need the following before you start:

- **Python 3.11**
- **[uv](https://docs.astral.sh/uv/)** — used to install dependencies
- **A PostgreSQL database** — a free [Render](https://render.com/) instance works fine
- **API keys** from the services below. All of them have free tiers:
  - [Groq](https://console.groq.com/)
  - [Tavily](https://tavily.com/)
  - [AviationStack](https://aviationstack.com/)
  - [OpenWeather](https://openweathermap.org/api)

### Installing

Clone the repository and move into it:

```bash
git clone https://github.com/Shaurya-Sanchay/Travel-Ai.git
cd Travel-Ai
```

Install the dependencies:

```bash
uv sync
```

*(Optional)* Build the prebuilt Wikivoyage destination knowledge base locally (also built automatically in the Docker image):

```bash
uv run python -m src.rag.build_kb
```

See [kb/ATTRIBUTION.md](kb/ATTRIBUTION.md) for Wikivoyage CC BY-SA 4.0 licensing details.

Create a file named `.env` in the project root and add your keys:

```dotenv
# Required
GROQ_API_KEY=your_groq_key
DATABASE_URL=postgresql://user:password@host:5432/dbname

# Service keys
TAVILY_API_KEY=your_tavily_key
AVIATIONSTACK_API_KEY=your_aviationstack_key
OPENWEATHER_API_KEY=your_openweather_key

# Optional
GROQ_MODEL=openai/gpt-oss-20b
```

Here's what each one is for:

| Variable | Required | What it's for |
|---|:---:|---|
| `GROQ_API_KEY` | ✅ | Powers the AI planning |
| `DATABASE_URL` | ✅ | Saves your trips so you can return to them |
| `TAVILY_API_KEY` | ✅ | Hotel search |
| `AVIATIONSTACK_API_KEY` | ✅ | Airport and airline information |
| `OPENWEATHER_API_KEY` | ✅ | Weather and forecasts |
| `GROQ_MODEL` | ❌ | Switch the AI model without editing any code |

Your `.env` file is ignored by Git. Never commit real keys.

Now start the app:

```bash
uv run python app.py
```

Open **<http://127.0.0.1:8000>** in your browser (interactive API docs are at **`/docs`** — e.g. [travelai-api-41pj.onrender.com/docs](https://travelai-api-41pj.onrender.com/docs)).

### Architecture Graph

```mermaid
flowchart LR
    S([START]) -->|full_pipeline| P[prepare_research]
    S -->|followup_itinerary| I[itinerary_agent]
    S -->|followup_qa| A[final_agent]
    P --> F[flight_agent]
    P --> H[hotel_agent]
    P --> W[weather_agent]
    P --> G["destination_guide<br/>Hybrid BM25 + ONNX / On-Demand KB / Tavily"]
    F --> I
    H --> I
    W --> I
    G --> I
    I --> M["map_stops<br/>Radius Filter + Proximity Ordering<br/>(Uncached stops lazy-geocoded in browser)"]
    M --> A
    A --> E([END])
```

See [Architecture Decisions](docs/DECISIONS.md) and [Changelog](CHANGELOG.md) for trade-off notes.

## 🎈 Usage <a name="usage"></a>

### Planning a trip

Type your request into the box at the bottom of the screen and press **Enter**.
Anything conversational works:

> Plan a 10 day Europe trip from India in April, mid-range budget

> I want a relaxed 5 day trip to Rome and Florence in September for two people

Not sure where to start? Click one of the suggestion cards on the home screen.

A first-turn plan typically takes **~40–110 seconds** (multi-city cold runs sit near the upper end), while follow-up messages on the same `thread_id` reuse saved flights, hotels, weather, and guide context from PostgreSQL.

### Using the trip builder

If you'd rather fill in fields than write a sentence, click the **sliders icon**
to the left of the message box. Enter your origin, destination, dates, duration,
number of travellers and budget, pick the things you're interested in, then hit
**Write my prompt**. Your request is composed for you, ready to send or edit.

### Reading your plan

Each result card includes a **Plan / Map / Details** toggle:

- **Plan**: The complete Markdown travel plan with inline guide citations (`[1]`, `[2]`) and a **Sources** list
- **Map**: An interactive Leaflet OpenStreetMap view plotting extracted itinerary stops by day (uncached stops stream in progressively via `/api/geocode`), with day filter pills, per-day route lines, and clickable stop chips
- **Details**: Retrieved guide source chips, per-node server timings (`timings_ms`), and raw flight/hotel/weather summaries

### Saving, exporting and revisiting

- Use the icons at the top of a result to **copy**, **download as Markdown**, **export Calendar (`.ics`)** or **print**
- Click **New trip** to start fresh
- Switch between **light and dark mode** with the sun/moon icon in the top bar

### Adaptive RAG+ Policy (LinUCB Contextual Bandit)

`destination_guide` uses a pure-NumPy **LinUCB contextual bandit** ([src/rl/bandit.py](src/rl/bandit.py), zero extra LLM calls and negligible RAM) to select among 4 retrieval strategies (`hybrid_balanced`, `semantic_deep`, `keyword_focused`, `hybrid_plus_web`) per query. Because retrieval is a single-step decision without MDP state transitions, it is a contextual bandit rather than full reinforcement learning. Bandit weights (`rl_bandit_state`) and decisions (`rl_decisions`) persist in **PostgreSQL** when `DATABASE_URL` is configured (falling back to process memory without a DB), and `POST /api/feedback` is rate-limited (`20 req / 60s` per session/IP, one vote per decision).

### Evaluation

Run retrieval Hit@K / MRR@K against the Wikivoyage KB, offline ablation + bandit simulation, or live RAG-on vs. RAG-off geocode grounding (`35 km` city-radius check):

```bash
uv run python -m src.eval.evaluate --mode retrieval --k 5
uv run python -m src.eval.evaluate --mode benchmark --k 5
uv run python -m src.eval.evaluate --mode grounding
```

#### Retrieval Ablation & Confidence Calibration (`n = 70`: `30` in-KB, `10` out-of-KB, `30` negatives across `4,235` chunks)

| Mode | In-KB Hit@5 (`n=30`) | In-KB MRR@5 (`n=30`) | Mean / p95 Latency | In-KB Kept (`n=30`) | Neg Rejected (`15` cal / `15` test) |
|---|---:|---:|---:|---:|---:|
| `bm25_only` | `1.000` | `0.8944` | `5.77 ms` / `9.22 ms` | — | — |
| `vector_only` (`bge-small-en-v1.5`) | `1.000` | `0.8444` | `25.39 ms` / `28.46 ms` | `1.000` | `0.9667` overall (`@0.62`) |
| **`hybrid_rrf`** *(production default)* | **`1.000`** | **`0.9667`** | `15.11 ms` / `21.37 ms` | `0.9667` (`29/30`) | **`0.9333` cal / `1.000` test** (`@0.62`) |
| `hybrid_plus_reranker` (`MiniLM-L-6-v2`) | `1.000` | `0.9278` | `659.29 ms` / `1,105.93 ms` | `1.000` | `1.000` (`30/30 @-9.5`) |

What these numbers actually show:
- **`Hit@5 = 1.000` does not separate the 4 modes**; **`MRR@5`** and **latency/RAM** do (`hybrid_rrf` achieves the highest MRR at `0.9667` in `15.11 ms`).
- **Out-of-KB fallback (`10/10`) is true by construction**: missing city names return `in_kb=False` and route to Tavily.
- **The cross-encoder reranker is off in production (`RAG_ENABLE_RERANKER=false`)**: it scored *lower* MRR (`0.9278` vs `0.9667`), added `~44x` latency, and raised offline process RSS from **`372.80 MB`** to **`694.91 MB`** (exceeding Render's 512 MB tier). Production uses calibrated cosine similarity (`RAG_MIN_DENSE_CONFIDENCE = 0.62`), rejecting `29/30` negatives while keeping `29/30` in-KB queries.

#### LinUCB Contextual Bandit (`200` rounds, *Simulated* synthetic rewards)

| Policy | Mean Reward | Cumulative Regret | Optimal Arm Rate (last 50) |
|---|---:|---:|---:|
| Oracle (upper bound) | `0.9007` | `0.00` | `1.000` |
| **LinUCB (`alpha=0.5`, simulated)** | **`0.8803`** | **`4.08`** | **`0.980`** |
| Random selection | `0.7084` | `38.46` | — |
| Fixed `hybrid_balanced` | `0.6736` | `45.42` | — |

> This comparison is **offline and simulated** across 3 synthetic reward regimes; on live well-known cities, the automatic grounding/citation reward saturates near `1.0`, so real-world differentiation depends on long-tail queries and user feedback.

#### Live Geocode Grounding Check (`35 km` city-radius bound, RAG ON vs. RAG OFF)

| Destination | RAG ON Grounding (`≤35 km`) | RAG ON `guide_ms` / `map_ms` | RAG OFF Grounding (`≤35 km`) | RAG OFF `map_ms` |
|---|---:|---:|---:|---:|
| `Kathmandu` (`3` days) | `0.8182` (`9/11`, max `12,132.86 km`) | `2,635 ms` / `2,260 ms` *(lazy)* | `1.000` (`11/11`, max `4.65 km`) | `27,976 ms` |
| `Marrakech` (`3` days) | `1.000` (`12/12`, max `4.66 km`) | `1,995 ms` / `28,853 ms` | `1.000` (`12/12`, max `4.66 km`) | `26,734 ms` |
| **Total (`n = 2`, `23` stops each)** | **`0.9130` (`21/23`)** | `2.0–2.6 s` guide overhead | **`1.000` (`23/23`)** | `delta = -0.087` |

> Earlier `150 km`-bound checks on `Paris` and `Tokyo` both scored `1.000` (`18/18` vs `24/24`). Tightening the radius to `35 km` on less-famous cities exposed geocoder/stop mismatches in `Kathmandu`, and RAG ON did **not** improve geocode grounding (`0.913` vs. `1.000`). Accordingly, we do **not** claim RAG reduces hallucination from this proxy; its measured value is returning `5` verifiable Wikivoyage/Tavily citations per trip in `~2.0–2.6 s`.

#### Runtime Memory, Parallel SSE & Live Follow-ups (Measured in Local Docker `travelai-app-1`)
- **Full-app container memory (`docker stats`, local Docker — not measured on Render's metrics graph yet)**:
  - **`285–360.8 MiB`** idle / warm index; **`297 MiB`** after an in-KB `Kathmandu` trip.
  - Adding `threads=1` (`batch_size=16`) to FastEmbed ONNXRuntime reduced container peak RSS after batch-embedding an on-demand `Edinburgh` city page from **`1.054 GiB`** down to **`494.3 MiB`** (still close to a `512 MB` limit; set `RAG_ENABLE_ONDEMAND_KB=false` for extra headroom).
- **Parallel research + Lazy map (`MAP_LAZY_GEOCODE=true`)**: `flight_agent`, `hotel_agent`, `weather_agent`, and `destination_guide` fan out in parallel (`~53–61 s` cold on-demand `Edinburgh` stream with `7` Wikivoyage citations), with server `map_ms` at **`2.0–2.7 s`**.
- **Live Follow-up & Radius Checks (`http://127.0.0.1:8001/api/travel/stream` + `/api/geocode`)**:
  - `followup_qa` (*"What currency should I use here?"*): **`16.1 s`** (incl. script wait; routed strictly to `["final_agent"]`, `166` chars).
  - `followup_itinerary` (*"Make Day 2 cheaper"*): routed to `["itinerary_agent", "map_stops", "final_agent"]`.
  - New trip on existing thread (*"now plan Rome"*): reset to full parallel pipeline (`is_followup: false`) with Rome citations.
  - `50 km` city-radius guard (`/api/geocode`): rejected `Times Square` in `Paris` (`result: null`) while returning `Eiffel Tower, Paris`.

## ⚠️ Limitations

- **Render free-tier lifecycle**: Free web services sleep after ~15 minutes of inactivity (`~50 s` cold wake-up), and Render free-tier PostgreSQL databases expire after `30` days unless upgraded or recreated.
- **Groq free-tier token limits**: `openai/gpt-oss-20b` on Groq's on-demand tier enforces `8,000` tokens/minute and `200,000` tokens/day; prompt payloads are capped and `ChatGroq` retries `429`s (causing occasional `~30s` backoff on rapid consecutive follow-ups).
- **Live flight pricing**: AviationStack's free tier restricts `list_airports` / `list_airlines` and does not provide live ticket prices (`flight_agent` degrades gracefully with LLM route guidance).
- **Knowledge base coverage**: The prebuilt Wikivoyage index covers up to 30 popular cities (`kb/index/`); uncached build-time fetches from Wikivoyage can occasionally rate-limit (`429`) tail cities, in which case queries fall back to Tavily web search when `TAVILY_API_KEY` is configured.
- **Geocoding throughput**: Nominatim enforces ~1 request/second on uncached lookups (cached in Redis when `REDIS_URL` is available, with Photon fallback and proxy-aware rate limiting on `/api/geocode`).
- **Memory budget on 512 MB hosts**: Enabling the cross-encoder reranker reaches `~695 MB` RSS offline, so [Dockerfile](Dockerfile) sets `RAG_ENABLE_RERANKER=false`. On-demand batch embedding pushes local Docker container RAM to **`494.3 MiB`** (`threads=1`), leaving narrow headroom on `512 MB` hosts unless `RAG_ENABLE_ONDEMAND_KB=false`.
- **No trip-history sidebar**: Conversations persist via PostgreSQL `thread_id` while open, and `New trip` resets the active thread, without a multi-trip history sidebar in the UI.

## 🤔 Troubleshooting <a name = "troubleshooting"></a>

<details>
<summary><b>The page loads but planning fails</b></summary>

Check the status pill in the top bar. If it says *API
unreachable*, the app has stopped — restart it with `uv run python app.py`.
Otherwise, check the terminal you started the app in for the error.
</details>

<details>
<summary><b>An error says the model does not exist</b></summary>

AI providers retire models over time. List the ones your key can use:

```bash
curl -s https://api.groq.com/openai/v1/models \
  -H "Authorization: Bearer $GROQ_API_KEY"
```

Pick one from the list and set it as `GROQ_MODEL` in your `.env` file.
</details>

<details>
<summary><b>An error says DATABASE_URL is missing</b></summary>

The app needs a PostgreSQL database to save your trips. Add a connection string
to your `.env` file — see [Installing](#getting_started).
</details>

<details>
<summary><b>Plans take a long time</b></summary>

This is expected. Several specialists research your trip in turn, and each step
involves live data and AI calls. 30–90 seconds is normal.
</details>

## 🤝 Contributing <a name = "contributing"></a>

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for setup, lint, and test checks. This project is actively being developed, so there's
plenty to pick up.

### Getting set up

1. **Fork** the repository and clone your fork
2. Follow [Getting Started](#getting_started) to install everything
3. Create a branch for your work:

```bash
git checkout -b feature/your-feature-name
```

### Making your changes

- Keep each pull request focused on one thing
- Match the style of the code around you
- Check the app still runs end to end before you open a pull request
- Never commit your `.env` file or any API keys

### Submitting your work

Commit with a message that says what changed and why:

```bash
git commit -m "Add support for multi-city trips"
```

Push to your fork:

```bash
git push origin feature/your-feature-name
```

Then open a **pull request** against `main` describing what you changed, why,
and how you tested it.

### Reporting bugs and suggesting ideas

Open an [issue](https://github.com/Shaurya-Sanchay/Travel-Ai/issues).
For bugs, include what you did, what you expected, what happened instead, and
any error output from the terminal.

## ✍️ Authors <a name = "authors"></a>

- **[Shaurya Sanchay](https://github.com/Shaurya-Sanchay)** — Maintainer of **TravelAI**, extending the multi-agent planner with:
  - Hybrid BM25 + ONNX (`fastembed`) Wikivoyage **RAG+** destination guide, query rewriting, Tavily fallback, and inline citations
  - Lightweight NumPy **LinUCB** contextual bandit for adaptive retrieval (`POST /api/feedback`, `GET /api/rl/stats`)
  - Structured itinerary stop extraction, Nominatim/Photon geocoding with Redis caching, proxy-aware `/api/geocode` rate limiting, and the **Leaflet** OpenStreetMap **Plan / Map** view
  - 45-question retrieval & geocode-grounding evaluation harness, memory profiling, and GitHub Actions CI + Docker build verification

## 🎉 Acknowledgements <a name = "acknowledgement"></a>

- Originally based on [TravelBrain](https://github.com/KalyanM45/TravelBrain-Multi-Agent-AI-Travel-Planner) by [KalyanM45](https://github.com/KalyanM45)
- [Groq](https://groq.com/) for fast AI inference
- [Tavily](https://tavily.com/), [AviationStack](https://aviationstack.com/) and
  [OpenWeather](https://openweathermap.org/) for the live travel data
- [Wikivoyage](https://en.wikivoyage.org/) (CC BY-SA 4.0) for destination guide content, [FastEmbed](https://github.com/qdrant/fastembed) for ONNX embeddings/reranking, and [Leaflet](https://leafletjs.com/) + [OpenStreetMap](https://www.openstreetmap.org/) for the interactive map

---

Licensed under the **GNU General Public License v3.0**. See [LICENSE](LICENSE).
