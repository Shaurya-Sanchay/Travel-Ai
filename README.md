<h1 align="center">TravelAI</h1>

<p align="center">
  <img src="https://img.shields.io/badge/status-in%20progress-f59e0b.svg" alt="Status">
  <a href="https://github.com/Shaurya-Sanchay/Travel-Ai/issues"><img src="https://img.shields.io/github/issues/Shaurya-Sanchay/Travel-Ai.svg" alt="GitHub Issues"></a>
  <a href="https://github.com/Shaurya-Sanchay/Travel-Ai/pulls"><img src="https://img.shields.io/github/issues-pr/Shaurya-Sanchay/Travel-Ai.svg" alt="GitHub Pull Requests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue.svg" alt="License"></a>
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
| 📚 **Destination Guide (RAG+)** | Cited local tips from Wikivoyage (hybrid BM25 + ONNX vectors + adaptive LinUCB policy, with Tavily fallback) |
| 🗺️ **Itinerary** | A realistic day-by-day plan grounded in retrieved guide snippets |
| 📍 **Interactive Map** | Extracted itinerary stops geocoded and plotted by day on an OpenStreetMap Leaflet view |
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

Open **<http://127.0.0.1:8000>** in your browser. If you see the planner with a
green *API connected* pill in the top bar, you're ready to go.

### Architecture Graph

```mermaid
flowchart LR
    S([START]) --> F[flight_agent]
    F --> H[hotel_agent]
    H --> W[weather_agent]
    W --> G[destination_guide<br/>Hybrid BM25 + ONNX + Rerank / Tavily]
    G --> I[itinerary_agent]
    I --> M[map_stops<br/>Structured Stops + Nominatim/Photon]
    M --> A[final_agent]
    A --> E([END])
```

## 🎈 Usage <a name="usage"></a>

### Planning a trip

Type your request into the box at the bottom of the screen and press **Enter**.
Anything conversational works:

> Plan a 10 day Europe trip from India in April, mid-range budget

> I want a relaxed 5 day trip to Rome and Florence in September for two people

Not sure where to start? Click one of the suggestion cards on the home screen.

A plan takes **30–90 seconds** to build, and you'll see each stage as it
progresses.

### Using the trip builder

If you'd rather fill in fields than write a sentence, click the **sliders icon**
to the left of the message box. Enter your origin, destination, dates, duration,
number of travellers and budget, pick the things you're interested in, then hit
**Write my prompt**. Your request is composed for you, ready to send or edit.

### Reading your plan

Each result card includes a **Plan / Map** toggle:

- **Plan**: The complete Markdown travel plan with inline guide citations (`[1]`, `[2]`) and a **Sources** list
- **Map**: An interactive Leaflet OpenStreetMap view plotting extracted itinerary stops by day, with day filter pills and clickable stop chips

### Saving, exporting and revisiting

- Use the icons at the top of a result to **copy**, **download as Markdown** or **print**
- Click **New trip** to start fresh
- Switch between **light and dark mode** with the sun/moon icon in the top bar

### Adaptive RAG+ Policy (Lightweight RL)

`destination_guide` uses a pure-NumPy **LinUCB contextual bandit** ([src/rl/bandit.py](src/rl/bandit.py), zero extra LLM calls and negligible RAM) to select among 4 retrieval strategies (`hybrid_balanced`, `semantic_deep`, `keyword_focused`, `hybrid_plus_web`) based on query context. It updates online from an automatic geocode-grounding/latency reward plus optional **👍 / 👎** feedback in the UI (`POST /api/feedback`, stats at `GET /api/rl/stats`).

### Evaluation

Run retrieval Hit@K / MRR@K against the Wikivoyage KB, or compare geocode grounding rates (a hallucination proxy) with RAG on vs. off:

```bash
uv run python -m src.eval.evaluate --mode retrieval --k 5
uv run python -m src.eval.evaluate --mode benchmark --k 5
uv run python -m src.eval.evaluate --mode grounding
```

#### Retrieval Ablation Benchmark (`n = 45`, `4,235`-chunk Wikivoyage KB)

| Mode | In-KB Hit@5 (`n=30`) | In-KB MRR@5 (`n=30`) | Mean / p95 Latency | Out-of-KB Fallback (`n=10`) | Negative Rejected (`n=5`) |
|---|---:|---:|---:|---:|---:|
| `bm25_only` | `1.000` | `0.8944` | `5.65 ms` / `9.18 ms` | `1.000` | — |
| `vector_only` (`bge-small-en-v1.5`) | `1.000` | `0.8444` | `27.37 ms` / `31.78 ms` | `1.000` | — |
| **`hybrid_rrf`** *(default in Docker)* | **`1.000`** | **`0.9667`** | `14.99 ms` / `22.71 ms` | `1.000` | — *(RRF rank score)* |
| `hybrid_plus_reranker` (`MiniLM-L-6-v2`) | `1.000` | `0.9278` | `591.19 ms` / `994.21 ms` | `1.000` | **`1.000`** (`30/30` kept at `-9.5`) |

> Peak RSS: `390.48 MB` without reranker (`RAG_ENABLE_RERANKER=false`) vs. `710.31 MB` with reranker loaded (`RAG_ENABLE_RERANKER=true`).

#### Confidence Threshold Sweep (`RAG_MIN_CONFIDENCE`, Reranker ON)

| Threshold | In-KB Kept (`n=30`) | Negative Rejected (`n=5`) |
|---:|---:|---:|
| `-12.0` | `1.000` | `0.000` |
| **`-10.5` / `-9.5`** | **`1.000`** | **`1.000`** |
| `-8.0` | `0.900` | `1.000` |
| `-5.0` | `0.633` | `1.000` |
| `0.0` | `0.167` | `1.000` |

#### LinUCB Contextual Bandit Simulation (`200` rounds, `3` trip regimes)

| Policy | Mean Reward | Cumulative Regret | Optimal Arm Rate (last 50) |
|---|---:|---:|---:|
| Oracle (upper bound) | `0.9007` | `0.00` | `1.000` |
| **LinUCB (`alpha=0.5`)** | **`0.8803`** | **`4.08`** | **`0.980`** |
| Random selection | `0.7084` | `38.46` | — |
| Fixed `hybrid_balanced` | `0.6736` | `45.42` | — |

#### Live End-to-End Scenarios Verified (`http://127.0.0.1:8000/api/travel`)

| Scenario | HTTP | Guide Sources | Map Points | `guide_ms` | `map_ms` | Total |
|---|---:|---|---:|---:|---:|---:|
| In-KB (`Paris`, 4 days) | `200` | `5` (`wikivoyage`) | `12` | `1,571 ms` | `25,703 ms` | `52.22 s` |
| Out-of-KB (`Edinburgh`, 3 days) | `200` | `1` (`tavily` fallback) | `12` | `11,760 ms` | `9,954 ms` | `41.40 s` |
| Follow-up (`Paris` same `thread_id`) | `200` | Resumed thread | `11` | `6,768 ms` | `33,392 ms` | `67.67 s` |
| Multi-city (`Amsterdam, Berlin, Prague`) | `200` | `5` (`wikivoyage`) | `12` | `12,482 ms` | `43,106 ms` | `110.06 s` |
| Legacy Postgres checkpoint (pre-RAG/Map fields) | `200` | Resumed without crash | `—` | `1,511 ms` | `—` | `101.89 s` |

#### Live RAG-on vs. RAG-off Geocode Grounding (`n = 2` destinations, `4` itineraries)

| Destination | RAG ON Grounding | RAG ON `guide_ms` / `map_ms` | RAG OFF Grounding | RAG OFF `map_ms` |
|---|---:|---:|---:|---:|
| `Paris` (`4` days) | `1.000` (`12/12` stops, `5` citations) | `3,223 ms` / `54,784 ms` | `1.000` (`12/12` stops) | `36,864 ms` |
| `Tokyo` (`5` days) | `1.000` (`6/6` stops, `5` citations) | `2,030 ms` / `41,924 ms` | `1.000` (`12/12` stops) | `53,248 ms` |
| **Total (`n = 2`)** | **`1.000` (`18/18`)** | `2.0–3.2 s` guide overhead | **`1.000` (`24/24`)** | `delta = 0.000` |

> Both modes achieved `1.000` geocode grounding on well-known cities (`Paris`, `Tokyo`), while RAG ON grounded the plans with `5` verifiable Wikivoyage citations per trip in `2.0–3.2 s`. The 3rd eval destination (`Rome`) hit Groq's `200,000` TPD cap on `openai/gpt-oss-20b` (`197,650 / 200,000` used). (`map_ms` above includes Nominatim `8s` read timeouts prior to cutting the timeout to `4s` in `geocode.py`.)

## ⚠️ Limitations

- **Groq free-tier token limits**: `openai/gpt-oss-20b` on Groq's on-demand tier enforces `8,000` tokens/minute and `200,000` tokens/day; prompt payloads are capped and `ChatGroq` retries `429`s, or you can switch `GROQ_MODEL` in `.env`.
- **Live flight pricing**: AviationStack's free tier restricts `list_airports` / `list_airlines` and does not provide live ticket prices (`flight_agent` degrades gracefully with LLM route guidance).
- **Knowledge base coverage**: The prebuilt Wikivoyage index covers 30 popular cities (`kb/index/`); other destinations fall back to Tavily web search when `TAVILY_API_KEY` is configured.
- **Geocoding throughput**: Nominatim enforces ~1 request/second on uncached lookups (cached in Redis when `REDIS_URL` is available, with Photon fallback and per-session rate limiting on `/api/geocode`).
- **Memory budget on 512 MB hosts**: Running both the embedding model and cross-encoder reranker reaches ~`700 MB` RSS, so [Dockerfile](Dockerfile) sets `RAG_ENABLE_RERANKER=false` by default (~`390 MB` RSS) to fit Render's 512 MB free tier.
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

Contributions are welcome. This project is actively being developed, so there's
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
